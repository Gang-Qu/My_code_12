"""Synthetic native sensor TIFFs, no private data or weights required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile

from frames import list_frames, read_frame
from settings import SETTINGS


class FrameIOTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        cfg = dict(SETTINGS)
        for key in ('train_y', 'train_depth', 'val_y', 'val_depth', 'real_dir'):
            cfg[key] = self.root/key
            cfg[key].mkdir()
        self.c = dict(cfg, expected_hw=None, sensor_hw=None, real_origin_xy=None, sim_origin_xy=None,
                      center_crop_hw=None, real_camera_profile='', sim_camera_profile='',
                      depth_min=.6, depth_max=9., depth_scale=1., input_encoding='linear',
                      black_level=0., white_level=None, gain=1., real_black_dn=None, real_dn_per_unit=None)
        self.y = np.arange(12*14, dtype=np.float32).reshape(12, 14)/100
        self.hw = (60, 85)
        self.pair = (cfg['train_y']/'a.tif', cfg['train_depth']/'a.tiff')
        self.tags = dict(origin_xy=[21, 8], sensor_hw=self.hw, units='linear')

    def test_splits_and_masks(self):
        c = dict(self.c, center_crop_hw=[8, 12], train_depth_policy='clip', min_train_depth_percent=100.)
        gt = np.full(self.y.shape, 0., np.float16)
        gt[3, 4:12] = [.25, 1., np.nan, 12., 2., 7., 9., np.inf]
        self.y[3, 9] = np.nan
        tifffile.imwrite(self.pair[0], self.y, metadata=self.tags)
        tifffile.imwrite(self.pair[1], gt, metadata=dict(units='m'))
        self.assertEqual(list_frames(c, 'train'), [self.pair])
        a = read_frame(c, 'train', self.pair, self.hw)
        b = read_frame(c, 'val', self.pair, self.hw)
        self.assertEqual(a['name'], 'a')
        self.assertEqual(a['origin_yx'], (9, 21))
        self.assertEqual(a['sensor_hw'], self.hw)
        self.assertEqual(a['gt'].shape, (8, 12))
        self.assertEqual(a['gt'].dtype, np.float32)
        self.assertEqual(a['valid'].dtype, np.bool_)
        self.assertEqual(a['valid'].sum(), 3)
        np.testing.assert_array_equal(a['gt'][a['valid']], [1,2,9])
        np.testing.assert_array_equal(a['gt'][~a['valid']], 0)
        self.assertTrue(a['y'].max() > 1.)
        self.assertFalse(a['measurement_valid'][1,8])
        for k in ('gt', 'valid', 'y', 'measurement_valid'):
            np.testing.assert_array_equal(a[k], b[k])
            self.assertTrue(np.isfinite(a[k]).all())
            self.assertTrue(a[k].flags.c_contiguous)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            list_frames(dict(c, val_y=c['train_y']), 'train')

    def test_untagged_crop_and_profile(self):
        c = dict(self.c, center_crop_hw=(8, 12))
        image = c['real_dir']/'raw.tiff'
        raw = np.full(self.y.shape, 3755, dtype=np.uint16)
        raw[4, 3] = 65504
        tifffile.imwrite(image, raw)
        pair, = list_frames(c, 'real')
        with self.assertRaisesRegex(ValueError, 'untagged uint16'):
            read_frame(c, 'real', pair, self.hw)
        profile = self.root/'profile.json'
        profile.write_text(json.dumps(dict(schema='dh_detector_v1', sensor_hw=self.hw, hot_yx=[[10, 25]],
            scene_camera_black_dn=255, scene_camera_white_dn=65504, scene_camera_dn_per_unit=5000)))
        c['real_camera_profile'] = str(profile)
        with self.assertRaisesRegex(ValueError, 'real_origin_xy'):
            read_frame(c, 'real', pair, self.hw)
        c['real_origin_xy'] = [21,8]
        r = read_frame(c, 'real', pair, self.hw)
        self.assertEqual(r['origin_yx'], (9, 21))
        self.assertIsNone(r['gt'])
        self.assertIsNone(r['valid'])
        self.assertFalse(r['measurement_valid'][1,4])  # hot pixel, global YX (10,25)
        self.assertFalse(r['measurement_valid'][2,2])  # saturated
        np.testing.assert_allclose(r['y'][r['measurement_valid']], .7)
        np.testing.assert_allclose(r['y'][1,4], .7)
        tifffile.imwrite(self.pair[0], raw, metadata=dict(self.tags, units='DN'))
        tifffile.imwrite(self.pair[1], np.ones_like(raw, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, 'sim_camera_profile'):
            read_frame(c, 'train', self.pair, self.hw)
        c['sim_camera_profile'] = str(profile)
        a = read_frame(c, 'train', self.pair, self.hw)
        np.testing.assert_array_equal(a['y'], r['y'])
        np.testing.assert_array_equal(a['valid'], r['measurement_valid'])

    def test_misregistered_labels_and_signal(self):
        def check(error, **extra):
            with self.assertRaisesRegex(ValueError, error):
                read_frame(dict(self.c, **extra), 'val', self.pair, self.hw)

        tifffile.imwrite(self.pair[0], self.y)
        tifffile.imwrite(self.pair[1], self.y)
        check('sim_origin_xy')
        tifffile.imwrite(self.pair[0], self.y, metadata=dict(self.tags, units='preview'))
        check('preview')
        tifffile.imwrite(self.pair[0], self.y, metadata=dict(self.tags, optical_config_v1=dict(checkpoint_sha256='a')))
        check('expected_hw', expected_hw=self.hw)
        check('Global Basis', sensor_hw=[61, 85])
        check('checkpoint_sha256', stage2_field_sha256='b')
        check('conflicts', sim_origin_xy=(21, 9))
        tifffile.imwrite(self.pair[1], self.y[:-1])
        check('registered depth')
        tifffile.imwrite(self.pair[1], self.y, metadata=dict(units='m'))
        check('depth_scale', depth_scale=.001)
        tifffile.imwrite(self.pair[1], self.y, metadata=dict(origin_xy=[11, 8]))
        check('conflicts')
        tifffile.imwrite(self.pair[1], self.y*1000, metadata=dict(units='mm', origin_xy=[21, 8]))
        a = read_frame(dict(self.c, depth_scale=.001), 'val', self.pair, self.hw)
        np.testing.assert_allclose(a['gt'][a['valid']], self.y[a['valid']], atol=1.e-6)


if __name__ == '__main__':
    unittest.main()
