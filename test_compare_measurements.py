"""Synthetic end-to-end tests, including raw saturation and profile checks."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from compare_measurements import COMPARE, run


class MeasurementComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.sim = root/'模拟'
        self.real = root/'实拍'
        self.sim.mkdir()
        self.real.mkdir()
        self.optical = np.full((10, 12), .25, np.float32)
        self.sensor = np.full((10, 12), 3255, np.uint16)
        self.sim_path = self.sim/'example.tiff'
        self.real_path = self.real/'test.tif'
        self.profile = root/'detector.json'
        self.profile.write_text(json.dumps(dict(
            schema='dh_detector_v1', sensor_hw=[10,12], scene_camera_black_dn=255,
            scene_camera_dn_per_unit=6000, scene_camera_white_dn=65504,
            gain_source='manual', use_empirical_flat=False, hot_yx=[[1, 1]])))
        self.c = dict(COMPARE, sim_dir=self.sim, real_dir=self.real, output_dir=root/'out',
                      real_camera_profile=self.profile, sim_camera_profile='', center_crop_hw=None,
                      expected_hw=None, real_origin_xy=None, sim_origin_xy=None, sensor_hw=None,
                      real_black_dn=None, real_dn_per_unit=None, real_white_dn=65504,
                      repair_hot_pixels=True, spatial_mode='tiles', input_encoding='linear',
                      black_level=0., gain=1., white_level=None)
        tifffile.imwrite(self.sim_path, self.optical, metadata={'units':'linear'})
        tifffile.imwrite(self.real_path, self.sensor)

    def test_original_detector_counts_are_distinct_from_preview_clipping(self):
        raw = self.sensor
        raw[1, 1], raw[0, 0], raw[0, 2], raw[0, 3] = 22222, 65504, 6500, 100
        tifffile.imwrite(self.real_path, raw)
        folder = run(self.c)
        data = json.loads((folder/'summary.json').read_text(encoding='utf-8'))['groups']
        self.assertGreater((folder/'distributions.png').stat().st_size, 1024)
        with (folder/'per_file.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        profile = data['real_profile']
        whole = profile['all']['median_of_files']
        self.assertAlmostEqual(whole['ge_one_fraction'], 2/120)
        self.assertAlmostEqual(whole['raw_saturated_fraction'], 1/120)
        self.assertAlmostEqual(whole['negative_fraction'], 1/120)
        self.assertAlmostEqual(whole['usable_fraction'], 118/120)
        self.assertAlmostEqual(whole['center_mean'], .5)
        self.assertGreater(whole['edge_minus_center'], 0)
        self.assertAlmostEqual(profile['usable']['median_of_files']['ge_one_fraction'], 1/118)
        self.assertAlmostEqual(profile['trial_dn_per_unit_unpaired'], 12000)
        legacy = data['real_legacy']['all']['median_of_files']
        self.assertAlmostEqual(legacy['p95'], 3255/65535)
        self.assertEqual(legacy['ge_one_fraction'], 0.)

    def test_manual_real_and_tagged_simulator_follow_same_crop(self):
        meta = dict(units='DN', profile_sha256=hashlib.sha256(self.profile.read_bytes()).hexdigest(),
                    black_dn=255, white_dn=65504, dn_per_linear_unit=6000,
                    empirical_flat=False, hot_replay=False)
        raw = self.sensor
        raw[0, :] = 65504
        tifffile.imwrite(self.sim_path, raw, metadata=meta)
        tifffile.imwrite(self.real_path, raw)
        cfg = dict(self.c, real_black_dn=255., real_dn_per_unit=6000., real_camera_profile='',
                   sim_camera_profile=self.profile, center_crop_hw=[6,8])
        result = json.loads((run(cfg)/'summary.json').read_text(encoding='utf-8'))['groups']
        self.assertEqual(result['simulation']['all']['pixels'], 48)
        self.assertEqual(result['simulation']['all']['median_of_files']['p95'], .5)
        self.assertEqual(result['real_manual']['usable_p95_ratio_to_sim'], 1)
        self.assertAlmostEqual(result['real_manual']['all']['median_of_files']['raw_saturated_fraction'], .1)
        with self.assertRaisesRegex(ValueError, 'tagged detector'):
            run(dict(cfg, sim_camera_profile=''))

    def test_no_profile_and_invalid_options(self):
        cfg = dict(self.c, real_camera_profile='')
        result = json.loads((run(cfg)/'summary.json').read_text(encoding='utf-8'))['groups']
        self.assertEqual(set(result), {'simulation', 'real_legacy'})
        with self.assertRaisesRegex(ValueError, 'real_camera_profile'):
            run(dict(self.c, real_dn_per_unit=100))
        with self.assertRaisesRegex(ValueError, 'max_files_per_group'):
            run(dict(cfg, max_files_per_group=0))

    def test_direct_flat_comparison_keeps_unmodified_legacy_control(self):
        dark,flat = self.real/'dark.tiff', self.real/'flat.tiff'
        tifffile.imwrite(dark,np.full_like(self.sensor,255))
        tifffile.imwrite(flat,np.full_like(self.sensor,12255))
        cfg = dict(self.c,real_camera_profile='',real_flat_correction=True,
                   real_dark_tiff=str(dark),real_flat_tiff=str(flat))
        groups = json.loads((run(cfg)/'summary.json').read_text(encoding='utf-8'))['groups']
        self.assertEqual(groups['real_flat']['usable']['files'],1)
        self.assertEqual(groups['real_flat']['usable']['median_of_files']['p95'],.25)
        self.assertAlmostEqual(groups['real_legacy']['usable']['median_of_files']['p95'],3255/65535)


if __name__ == '__main__':
    unittest.main()
