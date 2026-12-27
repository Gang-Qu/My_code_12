"""Frozen overview replay, using actual ViT-S with temporary local weights on CPU."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from overview import DepthModel, Overview, SETTINGS, area_reduce, global_hw


class TestOverview(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        previous = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, previous)
        self.frame = torch.rand(1, 1, 58, 77)
        self.origin, self.sensor = (7, 12), (130, 183)
        self.cfg = dict(SETTINGS, encoder='vits', depth_backend='da', attention_backend='sdpa',
                        global_max_side=47, da_model_type='metric', use_coordinate_prior=True,
                        metric_max_depth=20., da_weights=str(self.root/'official.pth'),
                        checkpoint='global_basis.pt', da_checkpoint='')

    def test_official_features_and_gradients(self):
        c = self.cfg
        src = DepthModel(c, load_pretrained=False).eval()
        torch.save(src.da.state_dict(), c['da_weights'])
        log = StringIO()
        with redirect_stdout(log):
            model = Overview(c, 'cpu')
        n = sum(p.numel() for p in src.da.parameters())
        self.assertIn(f'{n:,}/{n:,}', log.getvalue())
        self.assertEqual(model.feature_channels, 32)
        self.assertEqual(model.signature['coordinates'], 'none')
        json.dumps(model.signature)
        self.assertFalse(any(p.requires_grad for p in model.net.parameters()))
        self.assertFalse(model.net.training)
        frame = self.frame.requires_grad_()
        z, f = model(frame, self.origin, self.sensor, return_features=True)
        hw = global_hw(frame.shape[-2:], 47)
        with torch.no_grad():
            coarse = area_reduce(frame[0, 0], hw)
            expected = src.forward_global(coarse, frame.shape[-2:], self.origin, self.sensor)
        self.assertEqual(z.shape, (1, 1, *hw))
        self.assertEqual(f.shape, (1, 32, *hw))
        self.assertEqual(f.dtype, torch.float32)
        torch.testing.assert_close(z[0, 0], expected)
        torch.testing.assert_close(model(frame, self.origin, self.sensor), z)
        self.assertFalse(model.net.da.depth_head.scratch.output_conv2._forward_pre_hooks)
        head = torch.nn.Conv2d(model.feature_channels, 1, 1)
        (head(f) + z).mean().backward()
        self.assertIsNone(frame.grad)
        self.assertGreater(head.weight.grad.abs().sum().item(), 0.)
        with self.assertRaisesRegex(ValueError, 'sensor'):
            model(frame, (100, 1), self.sensor)

    def test_trained_relative_preserves_coordinates_and_calibration(self):
        for mode in ('tiles', 'phase'):
            with self.subTest(mode=mode):
                c = dict(self.cfg, da_model_type='relative', spatial_mode=mode,
                         phase_arch='legacy', use_refiner=True)
                src = DepthModel(c, load_pretrained=False).eval()
                with torch.no_grad():
                    src.coord_embed.weight.normal_(std=.025)
                    src.calibration.bias.fill_(-.123)
                path = self.root/'trained.pt'
                torch.save(dict(config=c, model=src.state_dict()), path)
                model = Overview(dict(self.cfg, da_checkpoint=str(path)), 'cpu')
                z = model(self.frame, self.origin, self.sensor)
                hw = tuple(self.frame.shape[-2:])
                origin, sensor = ((0, 0), hw) if mode == 'phase' else (self.origin, self.sensor)
                expected = src.forward_global(area_reduce(self.frame[0, 0], global_hw(hw, 47)),
                                              hw, origin, sensor)
                torch.testing.assert_close(z[0, 0], expected)
                self.assertEqual(model.signature['da_model_type'], 'relative')
                self.assertEqual(model.signature['coordinates'], 'frame' if mode == 'phase' else 'sensor')

    def test_reject_missing_calibration_wrong_backend_and_incomplete_state(self):
        with self.assertRaisesRegex(ValueError, 'metric calibration'):
            Overview(dict(self.cfg, da_model_type='relative'), 'cpu')
        pt = self.root/'other.pt'
        torch.save(dict(config={'depth_backend': 'yolo'}, model={}), pt)
        with self.assertRaisesRegex(ValueError, 'depth_backend'):
            Overview(dict(self.cfg, da_checkpoint=str(pt)), 'cpu')
        torch.save({'state_dict': {}}, self.cfg['da_weights'])
        with self.assertRaisesRegex(RuntimeError, 'Missing key'):
            Overview(self.cfg, 'cpu')


if __name__ == '__main__':
    unittest.main()
