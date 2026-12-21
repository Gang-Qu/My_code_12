"""Physical alignment, masked coarse supervision and controlled seam experiments."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from global_depth import (coarse_loss, fuse_depth, global_hw, sample_windows,
                          sensor_coordinates, training_overview)
from reconstruct_real import resolve_inference_geometry
from settings import SETTINGS, validate_spatial
from tile_inference import tiled_predict


class GlobalDepthTest(unittest.TestCase):
    def setUp(self):
        self.c = dict(SETTINGS, spatial_mode='tiles', depth_backend='da', use_global_depth=True,
                      tile_hw=[28, 42], overlap_hw=[14, 14], global_max_side=42,
                      global_blend=.5, global_loss_weight=.2, global_grid_hw=[2, 3])

    def test_roi_and_overlapping_pixel_alignment(self):
        hw, origin, coarse_hw = (79, 127), (17, 32), (19, 31)
        self.assertEqual(global_hw((3672, 5496), 672), (449, 672))
        coords = sensor_coordinates(coarse_hw, hw, origin, 'cpu')
        self.assertEqual(coords.shape, (1, 19, 31, 2))
        torch.testing.assert_close(coords[0, 0, 0], torch.tensor([16.5 + 79/38, 31.5 + 127/62]))
        coarse = torch.linspace(.7, 7, 19*31).reshape(coarse_hw)
        starts = [(17, 32), (17, 60), (68, 117)]
        z = sample_windows(coarse, hw, origin, starts, (28, 42))
        up = F.interpolate(coarse[None, None], size=hw, mode='bilinear', align_corners=False)[0, 0]
        torch.testing.assert_close(z, torch.stack((up[:28, :42], up[:28, 28:70], up[-28:, -42:])))
        torch.testing.assert_close(z[0, :, 28:], z[1, :, :14], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'outside ROI'):
            sample_windows(coarse, hw, origin, [(17, 31)], (28, 42))

    def test_coverage_weighted_supervision_and_gradients(self):
        y = np.ones((4, 4), np.float32)
        gt = np.full_like(y, np.nan)
        gt[0, 0] = 3.
        gt[2:, 2:] = 5.
        small, mass, mask = training_overview(y, gt, np.isfinite(gt), 2)
        torch.testing.assert_close(small, torch.ones(2, 2))
        z = torch.full((2, 2), 4., requires_grad=True)
        loss = coarse_loss(z, mass, mask)
        self.assertAlmostEqual(float(loss), 1.)
        loss.backward()
        torch.testing.assert_close(z.grad, torch.tensor([[.2, 0.], [0., -.8]]))
        z.grad = None
        local = torch.full((1, 4, 4), 3., requires_grad=True)
        fused = fuse_depth(local, z, (4, 4), (0, 0), [(0, 0)], self.c)
        torch.testing.assert_close(fused, torch.full_like(local, 3.5))
        fused.mean().backward()
        self.assertAlmostEqual(float(local.grad.sum()), .5, places=5)
        self.assertAlmostEqual(float(z.grad.sum()), .5, places=5)

    def test_foreground_against_large_background_offset(self):
        local = torch.tensor([[[.6, 8.], [8., 8.]]])
        corrected = fuse_depth(local, torch.ones(1, 1), (2, 2), (0, 0), [(0, 0)],
                               dict(self.c, global_grid_hw=[1, 1]))
        self.assertGreater(float(corrected.min()), 0.)
        self.assertLess(float(corrected.min()), self.c['depth_min'])

    def test_default_window_constant_offset_precision(self):
        local = torch.full((1, 588, 812), 4.45678)
        corrected = fuse_depth(local, torch.full((49, 73), 3.), (588, 812), (0, 0), [(0, 0)], self.c)
        torch.testing.assert_close(corrected, (local + 3.) * .5, atol=2e-5, rtol=0)

    def test_one_global_pass_preserves_native_detail(self):
        class Synthetic:
            calls = 0

            def forward_tiles(self, parts, origins, sensor_hw):
                return parts + torch.tensor([(x-9)/28 for _, x in origins])[:, None, None]

            def forward_global(self, overview, frame_hw, origin_yx, sensor_hw):
                self.calls += 1
                return torch.full_like(overview, 3.)

        frame = (torch.arange(98) % 2).float().repeat(56, 1) + 2.5
        for chunk in (1, 4):
            model = Synthetic()
            c = dict(self.c, global_grid_hw=[1, 1], global_blend=1., inference_batch_size=chunk)
            report = {}
            pred = tiled_predict(model, frame, c, (5, 9), (120, 200), diagnostics=report)
            self.assertEqual(model.calls, 1)
            torch.testing.assert_close(pred, frame)
            scores = report['tile_consistency']['horizontal']
            self.assertAlmostEqual(scores['local']['overlap_mae_m'], 1.)
            self.assertAlmostEqual(scores['corrected']['overlap_mae_m'], 0.)
            off = tiled_predict(model, frame, dict(c, use_global_depth=False), (5, 9), (120, 200))
            zero = tiled_predict(model, frame, dict(c, global_blend=0.), (5, 9), (120, 200))
            self.assertEqual(model.calls, 1)
            torch.testing.assert_close(off, zero, rtol=0, atol=0)

    def test_config_and_old_checkpoint_override(self):
        for key, bad in [('global_blend', 1.1), ('global_grid_hw', [0, 3]), ('global_loss_weight', -1),
                         ('global_max_side', 0), ('spatial_mode', 'phase'), ('depth_backend', 'yolo')]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_spatial(dict(self.c, **{key: bad}))
        old = {k: v for k, v in self.c.items() if 'global' not in k}
        resolve_inference_geometry(None, old, self.c)
        self.assertFalse(old.get('use_global_depth', False))
        resolve_inference_geometry(None, old, dict(self.c, inference_global_depth=True))
        self.assertEqual(old['global_grid_hw'], [2, 3])
        self.assertTrue(old['use_global_depth'])
        resolve_inference_geometry(None, old, dict(self.c, inference_global_depth=False))
        self.assertFalse(old['use_global_depth'])


if __name__ == '__main__':
    unittest.main()
