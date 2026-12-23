"""Native TIFF training windows must match read_pair and preserve source files."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from data import read_pair
from settings import SETTINGS
from tile_input import is_mapped_frame, mapped_training_frame, tile_read_stats
from train import optimization_batches, training_batches, training_frames, whole_frame


class MappedTrainingWindows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.row = dict(image=self.root/'frame.tiff', depth=self.root/'z.tiff')
        rng = np.random.default_rng(42)
        self.y = rng.uniform(-.02, 1.4, (173, 227)).astype(np.float32)
        self.z = rng.uniform(.2, 9.4, self.y.shape).astype(np.float32)
        self.y[20:30, 30:60] = np.nan
        self.y[90, 100:102] = [np.inf, -np.inf]
        self.z[80:82, 70:76] = [.6, 9., 0., np.nan, np.inf, -np.inf]
        self.cfg = dict(SETTINGS, tile_mmap=True, tile_read_mode='mmap',
                        training_input='raw', use_global_depth=False,
                        spatial_mode='tiles', center_crop_hw=[152, 206], expected_hw=None,
                        sensor_hw=None, tile_hw=[56, 84], overlap_hw=[14, 28], batch_size=4,
                        train_batches_per_frame=2, train_prefetch=False, overlap_loss_weight=.05)
        self.write()

    def write(self, *, compression=None, units='linear'):
        tifffile.imwrite(self.row['image'], self.y, compression=compression, metadata=dict(
            units=units, origin_xy=[17, 28], sensor_hw=[400, 500]))
        tifffile.imwrite(self.row['depth'], self.z, metadata=dict(units='m'))

    def batches(self, cfg, first=False):
        frames = training_frames([self.row], [0], cfg, True, first, cfg['min_train_depth_percent'])
        return [frame for _, frame, _ in optimization_batches(frames, cfg, 12)]

    def test_windows_masks_absolute_coords_and_full_preview(self):
        files = [p.read_bytes() for p in self.row.values()]
        reference = self.batches(dict(self.cfg, tile_mmap=False))
        for prefetch in [False, True]:
            c = dict(self.cfg, train_prefetch=prefetch)
            with patch('train.read_pair', side_effect=AssertionError('unexpected whole-frame decode')):
                mapped = self.batches(c)
            self.assertEqual(len(mapped), len(reference))
            for a, b in zip(mapped, reference):
                self.assertTrue(is_mapped_frame(a[3]['source_frame']))
                self.assertFalse(a[3]['source_frame'][0].values.flags.writeable)
                for name in ('sensor_hw', 'sensor_origin_yx', 'window_origins_yx', 'hw', 'crop_origin_yx'):
                    self.assertEqual(a[3][name], b[3][name])
                for got, expected in zip(a[:3], b[:3]):
                    np.testing.assert_array_equal(got, expected)
                    self.assertEqual(got.dtype, expected.dtype)
                    self.assertTrue(got.flags.writeable)
                full = whole_frame(a, self.row, c)
                expected = whole_frame(b, self.row, c)
                for got, want in zip(full[:3], expected[:3]):
                    np.testing.assert_array_equal(got, want)
                self.assertEqual(full[3], expected[3])
            self.assertEqual([p.read_bytes() for p in self.row.values()], files)

    def test_prefetch_keeps_multiple_batch_order_and_window_values(self):
        for first in (True, False):
            results = []
            for enabled in (False, True):
                c = dict(self.cfg, train_prefetch=enabled)
                batches = list(training_batches([self.row]*2, [1, 0], c, True, first, 0., 9))
                self.assertEqual([i for i, _, _ in batches], [1, 1, 0, 0])
                results.append(batches)
            for (_, a, _), (_, b, _) in zip(*results):
                self.assertEqual(a[3]['window_origins_yx'], b[3]['window_origins_yx'])
                for x, y in zip(a[:3], b[:3]):
                    np.testing.assert_array_equal(x, y)

    def test_bands_are_lazy_and_reuse_overlapping_sensor_rows(self):
        c = dict(self.cfg, tile_read_mode='bands')
        with patch('tile_input.np.memmap', side_effect=AssertionError('unexpected mmap')):
            frame = mapped_training_frame(self.row, c)
            self.assertTrue(is_mapped_frame(frame))
            self.assertEqual(tile_read_stats(frame), dict(mode='bands', read_bytes=0, read_calls=0))
            full = read_pair(self.row['image'], self.row['depth'], c, training=True)
            self.assertEqual(tile_read_stats(full), dict(mode='full', read_bytes=None, read_calls=None))
            self.assertEqual(frame[3]['sensor_origin_yx'], full[3]['sensor_origin_yx'])
            # Band reads use the uncropped file stride, preserving the crop origin.
            for region, nrows, calls in [
                (np.s_[20:45, 3:30], 25, 2), (np.s_[20:45, 99:200], 25, 2),
                (np.s_[33:85, 2:20], 65, 4), (np.s_[0:28, :], 85, 6),
                (np.s_[10:70], 85, 6), (np.s_[151:200, 180:220], 86, 8),
                (np.s_[:], 152, 10), (np.s_[76], 152, 10),
            ]:
                for actual, expected in zip(frame[:3], full[:3]):
                    np.testing.assert_array_equal(actual[region], expected[region])
                self.assertEqual(tile_read_stats(frame),
                                 dict(mode='bands', read_bytes=2*nrows*self.y.strides[0], read_calls=calls))
            self.assertEqual(tile_read_stats(mapped_training_frame(self.row, c))['read_bytes'], 0)
        legacy = dict(c)
        del legacy['tile_read_mode']
        self.assertEqual(tile_read_stats(mapped_training_frame(self.row, legacy)),
                         dict(mode='mmap', read_bytes=None, read_calls=None))

    def test_bands_and_full_reader_have_identical_training_batches(self):
        for crop, hw in [(None, [56, 84]), ([152, 206], [56, 84]), ([33, 65], [56, 84])]:
            c = dict(self.cfg, tile_read_mode='bands', train_prefetch=True, center_crop_hw=crop,
                     tile_hw=hw)
            reference = self.batches(dict(c, tile_mmap=False))
            batches = list(training_batches([self.row], [0], c, True, False, 0., 12))
            self.assertEqual(len(reference), len(batches))
            for (_, actual, _), expected in zip(batches, reference):
                self.assertEqual(actual[3]['window_origins_yx'], expected[3]['window_origins_yx'])
                self.assertEqual(tile_read_stats(actual[3]['source_frame'])['mode'], 'bands')
                for x, y in zip(actual[:3], expected[:3]):
                    np.testing.assert_array_equal(x, y)
                preview = whole_frame(actual, self.row, c)
                original = whole_frame(expected, self.row, c)
                for x, y in zip(preview[:3], original[:3]):
                    np.testing.assert_array_equal(x, y)
                self.assertEqual(preview[3], original[3])

    def test_sparse_fallback_and_first_pass_full_filter(self):
        self.z[:] = 0
        self.z[161, 215] = 3.
        self.write()
        self.assertEqual(self.batches(self.cfg, first=True), [None])
        c = dict(self.cfg, min_train_depth_percent=0.)
        b = self.batches(c, first=True)
        self.assertFalse(is_mapped_frame(b[0][3]['source_frame']))
        for mode in ('bands', 'mmap'):
            a = self.batches(dict(c, tile_read_mode=mode))
            self.assertEqual(len(a), len(b))
            for got, want in zip(a, b):
                self.assertEqual(got[3]['window_origins_yx'], want[3]['window_origins_yx'])
                for left, right in zip(got[:3], want[:3]):
                    np.testing.assert_array_equal(left, right)

    def test_unsupported_inputs_use_existing_reader(self):
        for update in (dict(spatial_mode='phase'), dict(use_global_depth=True),
                       dict(gain=2.), dict(black_level=1.), dict(white_level=1.),
                       dict(input_encoding='srgb'), dict(depth_scale=.001),
                       dict(sim_camera_profile='camera.json'), dict(expected_hw=[100, 100])):
            with self.subTest(update=update):
                self.assertIsNone(mapped_training_frame(self.row, dict(self.cfg, **update)))
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            mapped_training_frame(self.row, dict(self.cfg, sensor_hw=[400, 501]))
        self.write(compression='deflate')
        self.assertIsNone(mapped_training_frame(self.row, self.cfg))
        self.assertIsNone(mapped_training_frame(self.row, dict(self.cfg, tile_read_mode='bands')))
        self.assertFalse(is_mapped_frame(self.batches(self.cfg)[0][3]['source_frame']))
        self.write(units='DN')
        with self.assertRaisesRegex(ValueError, 'tagged detector DN'):
            self.batches(self.cfg)
        self.write()
        tifffile.imwrite(self.row['depth'], np.ones((3, 5), np.float32))
        with self.assertRaisesRegex(ValueError, 'requires registered'):
            self.batches(self.cfg)

    def test_linear_float_including_invalid_and_over_range(self):
        y, z, mask, meta = read_pair(self.row['image'], self.row['depth'], self.cfg, training=True)
        raw = self.y[10:162, 10:216]
        depth = self.z[10:162, 10:216]
        valid = np.isfinite(raw) & np.isfinite(depth) & (depth >= .6) & (depth <= 9.)
        np.testing.assert_array_equal(y, np.where(np.isfinite(raw), raw, 0))
        np.testing.assert_array_equal(z, np.where(valid, depth, 0))
        np.testing.assert_array_equal(mask, valid)
        self.assertEqual(int(valid.sum()), meta['supervised_pixels'])


if __name__ == '__main__':
    unittest.main()
