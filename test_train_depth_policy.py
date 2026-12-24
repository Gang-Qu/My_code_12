"""Training-only endpoint targets, native TIFF readers and texture geometry."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from data import clip_training_depth, keep_training_frame, read_pair
from settings import SETTINGS
from texture_pairs import read_texture_tiles
from tile_input import mapped_training_frame, tile_read_stats
from train import evaluate_training, training_batches, whole_frame


class TrainingDepthPolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.row = dict(image=self.root/'y.tiff', depth=self.root/'z.tiff')
        self.c = dict(SETTINGS, spatial_mode='tiles', training_input='raw', center_crop_hw=[3, 12],
                      depth_min=.6, depth_max=9., depth_scale=1., train_depth_policy='clip',
                      tile_mmap=True, expected_hw=None, use_global_depth=False)
        self.y = np.full((5, 16), .5, np.float32)
        self.y[1:4, 12:14] = np.nan
        self.z = np.full_like(self.y, 4.)
        self.z[1:4, 2:14] = [.2, .6, 2., 9., 12., 0., -1., np.nan, np.inf, -np.inf, 15., 3.]
        tifffile.imwrite(self.row['image'], self.y)
        tifffile.imwrite(self.row['depth'], self.z)

    def read(self, cfg, train=True, opt=True, audit=None):
        return read_pair(self.row['image'], self.row['depth'], cfg, training=train,
                         for_optimization=opt, audit=audit)

    def test_masks_selection_and_audit(self):
        audit = {}
        _, z, mask, info = self.read(self.c, audit=audit)
        expected = np.zeros((3, 12), np.float32)
        expected[:, :5] = [.6, .6, 2, 9, 9]
        np.testing.assert_array_equal(z, expected)
        np.testing.assert_array_equal(mask, expected > 0)
        self.assertEqual(info['train_clipped_pixels'], 6)
        self.assertEqual(info['train_supervised_pixels'], 15)
        self.assertEqual(info['supervised_pixels'], 9)
        self.assertEqual(info['pixel_counts']['invalid_measurement_in_range'], 3)
        self.assertEqual(audit['crop']['in_range'], 12)
        self.assertEqual(audit['crop']['above'], 6)
        self.assertFalse(keep_training_frame(info, 40.))
        self.assertTrue(keep_training_frame(info, 30.))

        expected[:, [0, 4]] = 0
        legacy = dict(self.c)
        del legacy['train_depth_policy']
        for cfg, training, opt in ((self.c, False, False), (self.c, False, True),
                                   (self.c, True, False), (legacy, True, True),
                                   (dict(self.c, train_depth_policy='ignore'), True, True)):
            _, z, mask, other = self.read(cfg, training, opt)
            np.testing.assert_array_equal(z, expected)
            np.testing.assert_array_equal(mask, expected > 0)
            self.assertEqual(other['pixel_counts'], info['pixel_counts'])
            self.assertEqual(other['depth_in_range_percent'], info['depth_in_range_percent'])

    def test_full_and_fast_paths_match_without_writing(self):
        for mode in ('bands', 'mmap'):
            cfg = dict(self.c, tile_read_mode=mode)
            ref = self.read(cfg)
            frame = mapped_training_frame(self.row, cfg)
            if mode == 'bands':
                self.assertEqual(tile_read_stats(frame)['read_bytes'], 0)
            for region in [np.s_[0:2, :5], np.s_[1:, 4:], np.s_[:]]:
                for plane, expected in zip(frame[:3], ref[:3]):
                    np.testing.assert_array_equal(plane[region], expected[region])
            np.testing.assert_array_equal(frame[2].any(axis=1), ref[2].any(axis=1))
        np.testing.assert_array_equal(tifffile.imread(self.row['depth']), self.z)

    def test_phase_raw_clips_only_optimization_labels(self):
        cfg = dict(self.c, spatial_mode='phase', min_train_depth_percent=30.)
        with self.assertRaisesRegex(ValueError, "training_input='raw'"):
            clip_training_depth(dict(cfg, training_input='prepared'))
        for current in (cfg, dict(cfg, phase_arch='fusion')):
            with self.subTest(arch=current.get('phase_arch')):
                self.assertTrue(clip_training_depth(current))
                batches = list(training_batches([self.row], [0], current, True, True, 30., 1))
                _, (_, target, valid, info), _ = batches[0]
                self.assertEqual(info['train_clipped_pixels'], 6)
                self.assertEqual(info['supervised_pixels'], 9)
                self.assertEqual(valid.sum(), 15)
                self.assertFalse(keep_training_frame(info, 40.))
                np.testing.assert_array_equal(target[0, :5], np.array([.6, .6, 2., 9., 9.], np.float32))
                for train in (True, False):
                    _, gt, mask, meta = self.read(current, train=train, opt=False)
                    self.assertEqual(meta['pixel_counts'], info['pixel_counts'])
                    self.assertEqual(mask.sum(), 9)
                    self.assertFalse(gt[:, [0, 4]].any())
        np.testing.assert_array_equal(tifffile.imread(self.row['depth']), self.z)

    def test_phase_fusion_absolute_sensor_position_after_center_crop(self):
        cfg = dict(self.c, spatial_mode='phase', phase_arch='fusion')
        tags = dict(sensor_hw=[31, 51], origin_xy=[11, 7])
        tifffile.imwrite(self.row['image'], self.y, metadata=dict(units='linear', **tags))
        for train in (True, False):
            _, _, _, info = self.read(cfg, train=train)
            self.assertEqual(info['sensor_hw'], [31, 51])
            self.assertEqual(info['crop_origin_yx'], [1, 2])
            self.assertEqual(info['sensor_origin_yx'], [7, 12])
        with self.assertRaisesRegex(ValueError, 'sim_origin_xy.*conflicts'):
            self.read(dict(cfg, sim_origin_xy=[12, 7]))
        tifffile.imwrite(self.row['image'], self.y)
        manual = dict(cfg, sensor_hw=tags['sensor_hw'], sim_origin_xy=tags['origin_xy'])
        self.assertEqual(self.read(manual)[3]['sensor_origin_yx'], [7, 12])
        with self.assertRaisesRegex(ValueError, 'sim_origin_xy'):
            self.read(dict(manual, sim_origin_xy=None))

    def test_phase_fusion_detector_mask_uses_absolute_coordinates(self):
        profile = self.root/'profile.json'
        profile.write_text(json.dumps(dict(scene_camera_black_dn=255, scene_camera_white_dn=65504,
                                           scene_camera_dn_per_unit=2000, sensor_hw=[31, 51],
                                           hot_yx=[[7, 12]])))
        dn = np.full(self.z.shape, 1255, np.uint16)
        tifffile.imwrite(self.row['image'], dn, metadata=dict(units='DN', origin_xy=[11, 7]))
        cfg = dict(self.c, spatial_mode='phase', phase_arch='fusion', sim_camera_profile=str(profile))
        _, z, valid, meta = self.read(cfg)
        self.assertEqual(meta['sensor_origin_yx'], [7, 12])
        self.assertFalse(valid[0, 0])
        self.assertEqual(z[0, 0], 0)
        self.assertTrue(valid[1, 0])
        self.assertAlmostEqual(z[1, 0], .6)

    def test_optimization_preview_and_training_metrics_use_distinct_targets(self):
        cfg = dict(self.c, min_train_depth_percent=30., train_prefetch=True,
                   tile_hw=[3, 12], overlap_hw=[1, 2], tile_read_mode='bands')
        for first, global_depth in ((True, False), (False, False), (False, True)):
            c = dict(cfg, use_global_depth=global_depth)
            batches = list(training_batches([self.row], [0], c, True, first, 30., 1))
            _, batch, _ = batches[0]
            _, z, valid, preview = whole_frame(batch, self.row, c)
            self.assertEqual(preview['train_clipped_pixels'], 6)
            self.assertEqual(valid.sum(), 15)
            np.testing.assert_array_equal(batch[1][0], z)
            np.testing.assert_array_equal(batch[2][0], valid)
            if global_depth:
                _, mass, coverage = batch[3]['overview']
                np.testing.assert_array_equal(mass.numpy(), z)
                np.testing.assert_array_equal(coverage.numpy(), valid)
        with patch('train.evaluate_frames') as evaluate:
            evaluate_training(None, cfg, [self.row], self.root, 'cpu', 1)
            _, _, (_, target, keep, _) = next(evaluate.call_args.args[2])
            self.assertEqual(keep.sum(), 9)
            self.assertFalse(target[:, [0, 4]].any())

    def test_scale_and_detector_mask_precede_clipping(self):
        profile = self.root/'profile.json'
        profile.write_text(json.dumps(dict(scene_camera_black_dn=255, scene_camera_white_dn=65504,
                                           scene_camera_dn_per_unit=2000, sensor_hw=[5, 16],
                                           hot_yx=[[1, 6]])))
        dn = np.full(self.z.shape, 1255, np.uint16)
        dn[1, 2] = 65504
        tifffile.imwrite(self.row['image'], dn, metadata=dict(units='DN'))
        tifffile.imwrite(self.row['depth'], self.z * 2)
        cfg = dict(self.c, sim_camera_profile=str(profile), depth_scale=.5)
        self.assertIsNone(mapped_training_frame(self.row, cfg))
        _, z, mask, _ = self.read(cfg)
        np.testing.assert_array_equal(z[0, :5], np.asarray([0, .6, 2, 9, 0], np.float32))
        np.testing.assert_array_equal(z[1, :5], np.asarray([.6, .6, 2, 9, 9], np.float32))
        np.testing.assert_array_equal(mask, z > 0)

    def test_tiff_range_guard_is_training_only(self):
        for bounds in ([.60000002384, 9.], None):
            tifffile.imwrite(self.row['image'], self.y, metadata=dict(
                units='linear', optical_config_v1=dict(depth_range_m=bounds)))
            self.read(self.c)
            self.assertIsNotNone(mapped_training_frame(self.row, self.c))
        tifffile.imwrite(self.row['image'], self.y, metadata=dict(
            units='linear', optical_config_v1=dict(depth_range_m=[1.5, 9.])))
        message = r'y.tiff.*optical_config_v1.depth_range_m=.*1.5.*depth_min.*0.6'
        with self.assertRaisesRegex(ValueError, message):
            self.read(self.c)
        for mode in ('bands', 'mmap'):
            with self.assertRaisesRegex(ValueError, message):
                mapped_training_frame(self.row, dict(self.c, tile_read_mode=mode))
        self.read(self.c, opt=False)
        self.read(dict(self.c, train_depth_policy='ignore'))

    def test_texture_pair_compares_unclipped_depths(self):
        alt = dict(image=self.root/'alt.tiff', depth=self.root/'other.tiff')
        self.row['texture_pair'] = alt
        tifffile.imwrite(alt['image'], self.y * .5)
        for depth in (12., 20.):
            z = self.z.copy()
            z[1, 6] = depth
            tifffile.imwrite(alt['depth'], z)
            for mode in ('full', 'bands', 'mmap'):
                cfg = dict(self.c, tile_mmap=mode != 'full', tile_read_mode=mode)
                source = self.read(cfg) if mode == 'full' else mapped_training_frame(self.row, cfg)
                meta = dict(source[3], source_frame=source, window_origins_yx=[(1, 2)])
                crops = [a[:][None] for a in source[:3]]
                if depth == 12.:
                    _, joint = read_texture_tiles(self.row, cfg, *crops, meta)
                    np.testing.assert_array_equal(joint, crops[2])
                else:
                    with self.assertRaisesRegex(ValueError, 'depth mismatch.*20.0 m vs 12.0'):
                        read_texture_tiles(self.row, cfg, *crops, meta)


if __name__ == '__main__':
    unittest.main()
