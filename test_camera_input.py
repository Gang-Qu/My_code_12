"""No real data or downloaded weights needed for detector-domain checks."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import tifffile

from data import measurement, read_pair
from prepare_dataset import signature
from settings import SETTINGS
from reconstruct_real import inference_model, run_real


class CameraInputTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.profile = self.root/'camera_profile.json'
        self.hw = (18, 24)
        self.hot = (7, 11)
        self.cfg = dict(SETTINGS, real_camera_profile=str(self.profile), center_crop_hw=None,
                        expected_hw=None, device='cpu', real_dir=str(self.root))
        self.record = dict(schema='dh_detector_v1', sensor_hw=self.hw,
                           scene_camera_black_dn=255., scene_camera_dn_per_unit=5000.,
                           scene_camera_white_dn=65504., use_empirical_flat=True,
                           response_grid=[[.53, .91], [.64, 1.]], hot_yx=[self.hot])
        self.profile.write_text(json.dumps(self.record))
        self.grid = np.asarray(Image.fromarray(np.array(self.record['response_grid'],np.float32))
                               .resize(self.hw[::-1], Image.Resampling.BILINEAR))
        self.raw = self.root/'real.tiff'
        self.dn = np.rint(255+5000*self.grid*.65).astype(np.uint16)

    def test_decoder_bad_pixel_nonfinite_and_near_saturation(self):
        for dtype in (np.uint16, np.float32):
            raw = self.dn.astype(dtype)
            raw[self.hot] = 48000
            raw[1, 0] = 65504
            raw[0, 1] = 6000
            raw[1, 1] = 252
            if dtype is np.float32:
                raw[10, 13] = np.nan
            tifffile.imwrite(self.raw, raw)
            y, ok = measurement(self.raw, self.cfg, real=True)
            self.assertLess(abs(y[self.hot]-.65), .00021)
            self.assertFalse(ok[self.hot] or ok[1,0])
            self.assertGreater(y[0,1], 1)
            self.assertLess(y[1,1], 0)
            self.assertTrue(np.isfinite(y).all())
            if dtype is np.float32:
                self.assertFalse(ok[10,13])
                self.assertAlmostEqual(y[10,13], .65, delta=.00021)

    def test_profile_applied_before_crop_at_native_sensor_origin(self):
        raw = self.dn.copy()
        raw[self.hot] = 57000
        tifffile.imwrite(self.raw, raw[3:13, 6:20])
        with self.assertRaisesRegex(ValueError, 'real_origin_xy'):
            measurement(self.raw, self.cfg, real=True)
        c = dict(self.cfg, center_crop_hw=(6, 8), real_origin_xy=[7,4])
        with patch('reconstruct_real.reconstruct', side_effect=lambda net,y,c,device,**kw: y*2):
            from unittest.mock import Mock
            run_real(Mock(), c, self.root/'result', 'cpu')
        with np.load(self.root/'result/0000_real.npz') as f:
            self.assertEqual(f['measurement'].shape,(6,8))
            np.testing.assert_allclose(f['measurement'], .65, atol=.00021)
            self.assertFalse(f['measurement_valid'][2,2])
            self.assertEqual(f['measurement_valid'].sum(), 47)
            self.assertEqual(json.loads(str(f['geometry_json']))['real_origin_xy'], [7,4])

    def test_simulated_dn_and_linear_tiffs_are_not_double_scaled(self):
        profile_id = hashlib.sha256(self.profile.read_bytes()).hexdigest()
        tifffile.imwrite(self.raw, self.dn[3:13,6:20], metadata=dict(
            units='DN', origin_xy=[7,4], empirical_flat=True, profile_sha256=profile_id,
            hot_replay=False, sensor_hw=list(self.hw)))
        with self.assertRaisesRegex(ValueError, 'sim_camera_profile'):
            measurement(self.raw, self.cfg)
        c = dict(self.cfg, sim_camera_profile=str(self.profile))
        gt = self.root/'z.tiff'
        tifffile.imwrite(gt, np.full((10,14), 6.25, np.float32))
        y, z, valid, _ = read_pair(self.raw, gt, c, training=True)
        np.testing.assert_allclose(y, .65, atol=.00021)
        np.testing.assert_array_equal(z, 6.25)
        self.assertTrue(valid.all())
        saved = signature(c)
        self.profile.write_text(json.dumps(dict(self.record, scene_camera_dn_per_unit=6000.)))
        self.assertNotEqual(saved, signature(c))
        with self.assertRaisesRegex(ValueError, "profile differs"):
            measurement(self.raw,c)
        f = np.full(self.hw, 1.6, np.float32)
        tifffile.imwrite(self.raw, f, metadata=dict(units='linear'))
        np.testing.assert_array_equal(measurement(self.raw,self.cfg)[0], f)
        with self.assertRaisesRegex(ValueError, "optical"):
            measurement(self.raw,c)

    def test_manual_scalar_and_checkpoint_override(self):
        tifffile.imwrite(self.raw, np.array([[255,2755,5255]],np.uint16))
        c = dict(self.cfg, real_camera_profile='', real_black_dn=255, real_dn_per_unit=5000)
        np.testing.assert_array_equal(measurement(self.raw, c, real=True)[0], [[0,.5,1]])
        with self.assertRaisesRegex(ValueError, 'not both'):
            measurement(self.raw, dict(c,real_camera_profile=self.profile),real=True)
        ck = dict(c, spatial_mode='phase', real_camera_profile='old.json', center_crop_hw=[10, 14])
        with patch('reconstruct_real.load_checkpoint', return_value=(None, ck)):
            _, restored, _ = inference_model(dict(self.cfg, inference_checkpoint='trained.pt'), None)
        self.assertEqual(restored['real_camera_profile'], str(self.profile))
        self.assertIsNone(restored['real_black_dn'])
        self.assertEqual(restored['center_crop_hw'],[10,14])

    def _flat_pair(self):
        row, col = np.indices(self.hw)
        dark = (230 + 2*row + col).astype(np.uint16)
        net = (1000 + 6*row + 42*col).astype(np.uint16)
        tifffile.imwrite(self.root/'dark.tif', dark)
        tifffile.imwrite(self.root/'flat.tif', dark + net)
        tifffile.imwrite(self.raw, dark + net//2)
        c = dict(self.cfg, real_camera_profile='', real_flat_correction=True,
                 real_dark_tiff=str(self.root/'dark.tif'), real_flat_tiff=str(self.root/'flat.tif'))
        return c, dark, net

    def test_dark_flat_ratio_with_bad_references_and_saturation(self):
        c, dark, net = self._flat_pair()
        frame = dark + net//2
        frame[0,0] = dark[0,0] - 30
        frame[0,2] = dark[0,2] + net[0,2]*2
        frame[10,3] = 65504
        dark[self.hot] = 4385
        flat = dark + net
        flat[3,3], flat[4,6], flat[12,12] = dark[3,3], dark[4,6] - 1, 65504
        flat[6,16] = dark[6,16]+2
        tifffile.imwrite(c['real_dark_tiff'], dark)
        tifffile.imwrite(c['real_flat_tiff'], flat)
        tifffile.imwrite(self.raw, frame)
        with self.assertWarnsRegex(UserWarning, 'overrides'):
            y, ok = measurement(self.raw,dict(c,real_camera_profile='not_read.json'),real=True)
        self.assertEqual(y.dtype,np.float32)
        self.assertEqual((~ok).sum(),6)
        self.assertFalse(ok[self.hot])
        self.assertAlmostEqual(y[0,0],-.03)
        self.assertEqual(y[0,2],2.)
        np.testing.assert_array_equal(y[~ok],.5)
        self.assertTrue(np.isfinite(y).all())

    def test_dark_flat_shared_by_real_scripts_before_crop(self):
        from optical_stage2.frames import list_frames
        from phase_guided_tiles.inputs import read_input
        from unittest.mock import Mock
        c, dark, net = self._flat_pair()
        tifffile.imwrite(self.raw,(dark+net//2)[3:13,6:20])
        c.update(real_origin_xy=[7,4],center_crop_hw=[6,8])
        pairs = list_frames(c,'real')
        self.assertEqual(len(pairs),1)
        joint = read_input(c,'real',pairs[0])
        self.assertEqual(joint['origin_yx'],(5,9))  # [7,4] one-based xy + a (2,3) center crop
        np.testing.assert_array_equal(joint['y'],.5)
        with patch('reconstruct_real.reconstruct', side_effect=lambda net,y,c,device,**kw: y*2):
            run_real(Mock(),c,self.root/'out','cpu')
        with np.load(self.root/'out/0000_real.npz') as f:
            np.testing.assert_array_equal(f['measurement'],joint['y'])
        linear = np.full(self.hw,1.3,np.float32)
        tifffile.imwrite(self.root/'sim.tiff',linear,metadata=dict(units='linear'))
        np.testing.assert_array_equal(measurement(self.root/'sim.tiff',c)[0],linear)

    def test_flat_toggle_uses_current_config_and_validates_paths(self):
        c, dark, net = self._flat_pair()
        old = dict(c,real_flat_correction=False,real_dark_tiff='unused',
                   real_black_dn=250.,real_dn_per_unit=5000.)
        with patch('reconstruct_real.load_checkpoint',return_value=(None, dict(c))):
            _,cfg,_ = inference_model(dict(old,inference_checkpoint='old.pt'),None)
        self.assertFalse(cfg['real_flat_correction'])
        np.testing.assert_allclose(measurement(self.raw,cfg,real=True)[0],(dark.astype(float)+net/2-250)/5000)
        with self.assertRaisesRegex(ValueError,'real_flat_min_dn'):
            measurement(self.raw,dict(c,real_flat_min_dn=0),real=True)
        with self.assertRaisesRegex(FileNotFoundError,'real_dark_tiff'):
            measurement(self.raw,dict(c,real_dark_tiff=str(self.root/'missing.tiff')),real=True)
        tifffile.imwrite(c['real_flat_tiff'],dark)
        with self.assertRaisesRegex(ValueError,'No usable'):
            measurement(self.raw,c,real=True)
        tifffile.imwrite(c['real_flat_tiff'],dark[:-1])
        with self.assertRaisesRegex(ValueError,'shape'):
            measurement(self.raw,c,real=True)


if __name__ == '__main__':
    unittest.main()
