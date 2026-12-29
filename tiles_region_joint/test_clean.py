"""Exercise absolute sensor alignment and reconstruction of the clear source, without model weights."""
import os
from pathlib import Path
from unittest.mock import patch
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import tifffile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from tiles_region_joint.clean import load_clean, optical_tags
from phase_guided_tiles.inputs import read_input
from settings import SETTINGS

BASIS = Path(os.environ.get('GLOBAL_BASIS_ROOT',ROOT.parent/'My_code_11'/'psf_global_basis')).resolve()


class CleanSource(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clean = self.root/'original'
        self.clean.mkdir()
        self.y = self.root/'scene.tiff'
        self.z = self.root/'depth.tiff'
        self.cfg = dict(SETTINGS, clean_dir=self.clean, clean_mode='aligned', basis_root=BASIS,
                        center_crop_hw=[3,5], sensor_hw=None, sim_origin_xy=None,
                        expected_hw=None, resize_before_inference_crop=False)
        self.meta = dict(sensor_hw=[12,16],origin_xy=[5,4])
        self.raw = np.arange(6*8,dtype=np.float32).reshape(6,8)/8
        tifffile.imwrite(self.y,self.raw,metadata=dict(self.meta,units='linear'))
        tifffile.imwrite(self.z,np.ones_like(self.raw),metadata=dict(self.meta,units='m'))

    def frame(self):
        return read_input(self.cfg,'sim',(self.y,self.z))

    def test_aligned_uncropped_linear_values(self):
        tifffile.imwrite(self.clean/'Scene.tif',self.raw,metadata=self.meta)
        self.assertIsNone(optical_tags(self.y))
        f = self.frame()
        self.assertEqual(f['origin_yx'],(4,5))
        f['gt'][:] = np.nan
        out = load_clean(self.cfg,self.y,f)
        np.testing.assert_array_equal(out,self.raw[1:4,1:6])
        self.assertEqual(out.dtype,np.float32)
        self.assertTrue(out.flags.writeable)
        self.assertGreater(out.max(),1.)

    def test_refuse_wrong_units_coordinates_and_aliases(self):
        f = self.frame()
        with self.assertRaisesRegex(ValueError,'clear intensity'):
            load_clean(dict(self.cfg,clean_dir=self.root),self.y,f)
        p = self.clean/'scene.tif'
        tifffile.imwrite(p,self.raw,metadata=dict(self.meta,origin_xy=[6,4]))
        with self.assertRaisesRegex(ValueError,'origin_xy'):
            load_clean(self.cfg,self.y,f)
        invalid = self.raw.copy()
        invalid[1,1] = np.nan
        tifffile.imwrite(p,invalid)
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            load_clean(self.cfg,self.y,f)
        with self.assertRaisesRegex(ValueError,'gain'):
            load_clean(dict(self.cfg,gain=2.),self.y,f)
        tifffile.imwrite(self.y,np.ones((6,8),np.uint16))
        with self.assertRaisesRegex(ValueError,'floating-point'):
            optical_tags(self.y)

    def test_npy_and_ambiguity(self):
        np.save(self.clean/'scene.npy',self.raw)
        np.testing.assert_array_equal(load_clean(self.cfg,self.y,self.frame()),self.raw[1:4,1:6])
        tifffile.imwrite(self.clean/'scene.tiff',self.raw)
        with self.assertRaisesRegex(ValueError,'exactly one'):
            load_clean(self.cfg,self.y,self.frame())

    @unittest.skipUnless((BASIS/'field_scene.py').is_file(),'Set BASIS_ROOT to psf_global_basis')
    def test_rgb_resampling_matches_original_simulator(self):
        rgb = np.random.default_rng(81).integers(0,256,(5,7,3),dtype=np.uint8)
        Image.fromarray(rgb).save(self.clean/'scene.png')
        tifffile.imwrite(self.root/'source_depth.tif',np.ones((5,7),np.float32))
        # Keep bare My_code_11 imports isolated, including during unittest discovery.
        with patch.object(sys, 'path', [str(BASIS), *sys.path]), patch.dict(sys.modules):
            for name in ('data','field_scene','field_project','basis_model','row_projection','sensor_radiometry'):
                sys.modules.pop(name,None)
            from field_scene import _prepare_scene, _optical_config
            c = dict(scene_image_path=self.clean/'scene.png',scene_depth_image_path=self.root/'source_depth.tif',
                     scene_resize_hw=(9,13),scene_center_crop_hw=(6,8),scene_intensity_encoding='srgb')
            hw = (12,16)
            expected,_,xy = _prepare_scene(c,hw)
            optical = _optical_config(c,dict(sensor_hw=hw),'float32')
        tifffile.imwrite(self.y,np.zeros_like(expected),metadata=dict(
            sensor_hw=hw,origin_xy=xy,units='linear',optical_config_v1=optical))
        self.assertEqual(optical_tags(self.y)['scene_resize_hw'],[9,13])
        cfg = dict(self.cfg,clean_mode='source',clean_intensity_encoding='linear')
        out = load_clean(cfg,self.y,self.frame())
        np.testing.assert_array_equal(out,expected[1:4,1:6])


if __name__=='__main__':
    unittest.main()
