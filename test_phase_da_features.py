"""The optional phase feature tap must preserve DA predictions and gradients."""
import unittest

import torch

from model import DepthModel
from settings import SETTINGS


class PhaseDAFeaturesTests(unittest.TestCase):
    def test_metric_and_relative_share_native_decoder_tap(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        for mode in ('metric', 'relative'):
            with self.subTest(mode=mode):
                c = dict(SETTINGS, depth_backend='da', da_model_type=mode, encoder='vits',
                         spatial_mode='phase', phase_mask_mode='fixed', freeze_da=False,
                         freeze_encoder=False, use_coordinate_prior=True, use_refiner=False)
                da = DepthModel(c, load_pretrained=False).da.eval()
                keys = list(da.state_dict())
                x = torch.randn(2, 3, 42, 70)
                positions = torch.randn(2, 15, da.pretrained.embed_dim, requires_grad=True)
                conv = da.depth_head.scratch.output_conv1
                captured = []
                with torch.no_grad(), conv.register_forward_hook(
                        lambda _layer, _inputs, out: captured.append(out)):
                    reference = da(x, coord_tokens=positions)
                depth, features = da(x, coord_tokens=positions, return_features=True)
                self.assertEqual(depth.shape, (2, 42, 70))
                self.assertEqual(features.shape, (2, 32, 24, 40))
                self.assertTrue(torch.equal(depth, reference))
                self.assertTrue(torch.equal(features, captured[0]))
                self.assertEqual(keys, list(da.state_dict()))
                features.square().mean().backward()
                for grad in (conv.weight.grad, positions.grad):
                    self.assertIsNotNone(grad)
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum().item(), 0.)
                self.assertIsNone(da.depth_head.scratch.output_conv2[0].weight.grad)


if __name__ == '__main__':
    unittest.main()
