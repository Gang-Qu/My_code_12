"""Two original checkpoints, the same detector coordinates and no training."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile
import torch

if __package__:
    from .inputs import list_inputs, load_models, phase_inference, read_input
else:
    from inputs import list_inputs, load_models, phase_inference, read_input
from model import DepthModel
from reconstruct_real import sampling_rule, reconstruct
from settings import SETTINGS


class TwoRuns(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = dict(SETTINGS, device='cpu', inference_batch_size=2, phase_batch_size=3,
                        center_crop_hw=[39, 61], sensor_hw=None, expected_hw=None,
                        tile_hw=None, overlap_hw=None, tiles_checkpoint=self.root/'tiles.pt',
                        phase_checkpoint=self.root/'phase.pt', val_y=self.root/'sim',
                        val_depth=self.root/'depth', real_dir=self.root/'real',
                        real_black_dn=250., real_dn_per_unit=1000., real_white_dn=65504.,
                        sim_camera_profile='', real_camera_profile='')
        for key in ('val_y','val_depth','real_dir'):
            self.cfg[key].mkdir()
        array = np.arange(43*66, dtype=np.float32).reshape(43,66)%200/1000
        tags = {'sensor_hw':[90,145], 'origin_xy':[21,7]}
        tifffile.imwrite(self.cfg['val_y']/'scene.tiff', array, metadata=dict(tags, units='linear'))
        gt = 1+array
        gt[3,4:8] = [np.nan, -1., 0., 10.]
        tifffile.imwrite(self.cfg['val_depth']/'scene.tif', gt, metadata=dict(tags, units='m'))
        tifffile.imwrite(self.cfg['real_dir']/'scene.tif', np.rint(array*1000+250).astype(np.uint16),
                         metadata=tags)
        self.tile = self._save('tiles')
        self.phase = self._save('phase')

    def _save(self, mode):
        cfg = dict(SETTINGS, spatial_mode=mode, depth_backend='psf_lite', psf_lite_width=8,
                   device='cpu', use_refiner=True, use_coordinate_prior=True, phase_grid_xy=[3,2],
                   phase_mask_mode='regular', phase_mask_seed=93, tile_hw=[32,45], overlap_hw=[6,11])
        toy = DepthModel(cfg, load_pretrained=False).eval()
        torch.save(dict(rule=sampling_rule(cfg), model=toy.state_dict(), config=cfg),
                   self.cfg[mode+'_checkpoint'])
        return toy

    def test_native_and_legacy(self):
        t, tc, p, pc = load_models(self.cfg, 'cpu', self.root)
        for net, mode in ((t, 'tiles'), (p,'phase')):
            self.assertFalse(net.training or any(q.requires_grad for q in net.parameters()))
            report = json.loads((self.root/(mode+'_weight_load.json')).read_text())
            self.assertEqual(report['loaded_numel'], sum(v.numel() for v in net.parameters()))
        self.assertEqual(tc['tile_hw'], [32,45])
        self.assertEqual(pc['phase_grid_xy'], [3,2])
        self.assertEqual(pc['phase_mask_mode'], 'regular')
        self.assertEqual(pc['phase_mask_seed'], 93)
        self.assertEqual(pc['inference_batch_size'], 3)
        frames = [read_input(self.cfg, split, list_inputs(self.cfg, split)[0]) for split in ('sim','real')]
        sim, real = frames
        self.assertEqual(sim['origin_yx'], (8,22))
        self.assertEqual(sim['sensor_hw'], (90,145))
        self.assertEqual(sim['valid'].sum(), 39*61-4)
        self.assertTrue(np.all(sim['gt'][~sim['valid']] == 0))
        self.assertIsNone(real['gt'])
        self.assertIsNone(real['valid'])
        self.assertEqual(sim['origin_yx'], real['origin_yx'])
        np.testing.assert_allclose(sim['y'], real['y'], atol=1.e-7)
        expected = reconstruct(self.phase, sim['y'], pc, 'cpu')
        actual = phase_inference(p, pc, sim, 'cpu')
        np.testing.assert_array_equal(actual.numpy(), expected)
        torch.testing.assert_close(phase_inference(p, pc, real, 'cpu'), actual)
        self.assertFalse(actual.requires_grad)

    def test_misconfigured_checkpoint_resize_and_origin(self):
        with self.assertRaisesRegex(ValueError, "expected spatial_mode"):
            load_models(dict(self.cfg, tiles_checkpoint=self.cfg['phase_checkpoint']), 'cpu', self.root)
        with self.assertRaisesRegex(ValueError, 'expected_hw'):
            list_inputs(dict(self.cfg, expected_hw=[43,66]), 'sim')
        pair = list_inputs(self.cfg, 'sim')[0]
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            read_input(dict(self.cfg, sim_origin_xy=[1,1]), 'sim', pair)
        tifffile.imwrite(pair[1], np.ones((43,66), dtype=np.float32),
                         metadata={'sensor_hw':[100,145], 'origin_xy':[21,7]})
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            read_input(self.cfg, 'sim', pair)
        with self.assertRaisesRegex(ValueError, 'phase_batch_size'):
            load_models(dict(self.cfg, phase_batch_size=0), 'cpu', self.root)
        with self.assertRaisesRegex(ValueError, 'requires CUDA'):
            load_models(dict(self.cfg, inference_precision='float16'), 'cpu', self.root)
        with self.assertRaisesRegex(ValueError, 'tiles_checkpoint'):
            torch.save({'model': {}}, self.cfg['tiles_checkpoint'])
            load_models(self.cfg, 'cpu', self.root)

    def test_absolute_fusion_coordinates(self):
        frame = read_input(self.cfg, 'sim', list_inputs(self.cfg, 'sim')[0])
        config = dict(self.cfg, phase_arch='fusion', inference_precision='float32')
        calls = []

        class Capture:
            def forward_frame(self, x, batch_size, **kwargs):
                calls.append(kwargs)
                return x.clone()

        phase_inference(Capture(), config, frame, 'cpu')
        self.assertEqual(calls, [dict(sensor_origin_yx=frame['origin_yx'], sensor_hw=frame['sensor_hw'])])


if __name__ == '__main__':
    unittest.main()
