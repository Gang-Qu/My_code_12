import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from data import apply_sensor_crop, center_region, measurement, read_pair
from settings import SETTINGS


class SensorGeometryTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.image = self.folder / 'measurement.tiff'
        self.depth = self.folder / 'depth.tiff'
        self.a = np.arange(9*16, dtype=np.float32).reshape(9, 16) / 144
        tifffile.imwrite(self.depth, 1 + self.a)
        self.c = dict(SETTINGS, spatial_mode='tiles', sensor_hw=None, sim_origin_xy=None,
                      real_origin_xy=None, expected_hw=None, center_crop_hw=[5, 10],
                      sim_camera_profile='', real_camera_profile='')

    def test_tagged_linear_tile_origin_and_single_read(self):
        tifffile.imwrite(self.image, self.a, metadata=dict(
            units='linear', origin_xy=[17, 8], sensor_hw=[28, 46]))
        with patch('tifffile.TiffFile', wraps=tifffile.TiffFile) as opens:
            y, z, valid, meta = read_pair(self.image, self.depth, self.c, training=True)
        self.assertEqual(opens.call_count, 2)  # one per raster, no extra metadata read
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(y, self.a[2:7, 3:13])
        np.testing.assert_array_equal(z, 1+y)
        self.assertEqual(meta['sensor_hw'], [28, 46])
        self.assertEqual(meta['crop_origin_yx'], [2, 3])
        self.assertEqual(meta['sensor_origin_yx'], [9, 19])
        self.assertEqual(read_pair(self.image, self.depth, self.c)[3], meta)

    def test_untagged_frame_manual_crop_and_legacy(self):
        tifffile.imwrite(self.image, self.a)
        meta = read_pair(self.image, self.depth, self.c)[3]
        self.assertEqual(meta['sensor_hw'], [9, 16])
        self.assertEqual(meta['sensor_origin_yx'], [2, 3])
        c = dict(self.c, sensor_hw=[28, 46], sim_origin_xy=[17, 8])
        self.assertEqual(read_pair(self.image, self.depth, c)[3]['sensor_origin_yx'], [9, 19])
        old = dict(c, spatial_mode='phase', sim_origin_xy=None)
        self.assertNotIn('sensor_hw', read_pair(self.image, self.depth, old)[3])
        for update, error in [
            (dict(sim_origin_xy=None), 'sim_origin_xy'),
            (dict(sim_origin_xy=[0, 1]), 'positive integers'),
            (dict(sim_origin_xy=[40, 2]), 'exceed sensor_hw'),
            (dict(sensor_hw=None), 'Set sensor_hw'),
        ]:
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, error):
                read_pair(self.image, self.depth, dict(c, **update))

    def test_conflicting_sources_and_invalid_crop(self):
        tifffile.imwrite(self.image, self.a, metadata=dict(origin_xy=[17, 8], sensor_hw=[28, 46]))
        for override in [dict(sensor_hw=[30, 46]), dict(sim_origin_xy=[17, 7])]:
            with self.assertRaisesRegex(ValueError, 'conflicts with'):
                read_pair(self.image, self.depth, dict(self.c, **override))
        _, meta = center_region((9, 16), (8, 16), self.c)
        with self.assertRaisesRegex(ValueError, 'expected_hw'):
            apply_sensor_crop(meta, dict(sensor_hw=[28, 46], sensor_origin_yx=[7, 16]))

    def test_camera_and_linear_paths_use_same_origin_for_calibration_and_coordinates(self):
        profile = self.folder / 'profile.json'
        profile.write_text(json.dumps(dict(
            schema='dh_detector_v1', sensor_hw=[28, 46], scene_camera_black_dn=255,
            scene_camera_dn_per_unit=5000, scene_camera_white_dn=65504,
            use_empirical_flat=False, hot_yx=[[10, 20]])))
        dn = np.full(self.a.shape, 2755, np.uint16)
        dn[3, 4] = 65504
        for real in (True, False):
            tags = None if real else dict(units='DN', origin_xy=[17, 8], hot_replay=True)
            tifffile.imwrite(self.image, dn, metadata=tags)
            c = dict(self.c, real_camera_profile=str(profile), real_origin_xy=[17, 8],
                     sim_camera_profile=str(profile))
            sensor = {}
            y, good = measurement(self.image, c, real=real, sensor_meta=sensor)
            self.assertEqual(sensor, dict(sensor_hw=[28, 46], sensor_origin_yx=[7, 16]))
            self.assertFalse(good[3, 4])
            np.testing.assert_array_equal(y, .5)
            _, meta = center_region(y.shape, y.shape, c)
            apply_sensor_crop(meta, sensor)
            self.assertEqual(meta['sensor_origin_yx'], [9, 19])
            with self.assertRaisesRegex(ValueError, 'conflicts with'):
                measurement(self.image, dict(c, sensor_hw=[28, 45]), real=real, sensor_meta={})


if __name__ == '__main__':
    unittest.main()
