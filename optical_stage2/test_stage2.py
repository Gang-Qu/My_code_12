"""Run training, replay and real-mode inference on temporary TIFFs and synthetic checkpoints."""
import json
from pathlib import Path
import unittest

import numpy as np
import tifffile
import torch

import test_calibrated as fixture
from overview import DepthModel
from run_stage2 import PARENT, run


@unittest.skipUnless(fixture.MATCH.is_file(), 'requires sibling My_code_11/psf_global_basis')
class TestStage2(unittest.TestCase):
    def test_train_eval_real(self):
        setup = fixture.CalibratedTest()
        setup.setUp()
        self.addCleanup(setup.doCleanups)
        root = setup.cfg['checkpoint'].parent
        dirs = {d:root/d for d in ('train_y','train_depth','val_y','val_depth','real_dir')}
        for folder in dirs.values():
            folder.mkdir()
        rng = np.random.default_rng(12)
        for split in ('train','val'):
            y = rng.random((80,160), dtype=np.float32)
            gt = 1.1 + 1.8 * rng.random(y.shape, dtype=np.float32)
            gt[:2] = np.nan
            tifffile.imwrite(dirs[split+'_y']/'sample.tif', y)
            tifffile.imwrite(dirs[split+'_depth']/'sample.tiff', gt)
        tifffile.imwrite(dirs['real_dir']/'sample.tif', y)
        da = root/'da.pt'
        config = dict(PARENT, encoder='vits', depth_backend='da', spatial_mode='tiles',
                      use_coordinate_prior=True)
        m = DepthModel(config, load_pretrained=False)
        torch.save(dict(model=m.state_dict(), config=config), da)
        del m
        opts = dict(setup.cfg, **dirs, da_checkpoint=str(da), global_max_side=56,
                    depth_min=1., depth_max=3., center_crop_hw=(73,147), device='cpu',
                    epochs=1, real_each_epoch=False, output=root/'output', test_save_npz=True)
        train = run(opts)
        self.assertTrue((train/'best.pt').exists() and (train/'epoch_0001.pt').exists())
        self.assertTrue((train/'train_epoch_0001.png').exists())
        report = json.loads((train/'val_0001'/'comparison.json').read_text())
        self.assertEqual(set(report), {'fusion','without_optics','da'})
        self.assertEqual(report['fusion']['valid_pixels'], 73*147)
        self.assertTrue((train/'val_0001'/'depth_bins.png').exists())
        npz = np.load(train/'val_0001'/'sample.npz')
        self.assertEqual(json.loads(str(npz['geometry_json']))['sensor_origin_yx'], [3,6])
        self.assertEqual(npz['depth_m'].shape, (73,147))
        self.assertEqual(len(list((root/'cache'/'scores').rglob('*.pt'))), 2)
        opts.update(fusion_checkpoint=train/'best.pt', test_save_npz=False)
        for mode, split in [('eval','val'), ('real','real')]:
            folder = run(dict(opts, mode=mode))/split
            d = tifffile.imread(folder/'sample_depth_m.tiff')
            self.assertEqual(d.dtype, np.float32)
            self.assertFalse((folder/'sample.npz').exists())
            np.testing.assert_allclose(d, npz['depth_m'], rtol=0, atol=0)
        npz.close()
        self.assertEqual(len(list((root/'cache'/'scores').rglob('*.pt'))), 2)
        with self.assertRaisesRegex(ValueError, 'texture_floor'):
            run(dict(opts, mode='real', texture_floor=.2))


if __name__ == '__main__':
    unittest.main()
