"""Numerical checks for the fixed optical encoder, independent of network fitting."""
import unittest

import torch
from torch.nn import functional as F

from psf_correlation import SparseCorrelation


def reference(residual, row, col, scale, lag_y, lag_x, floor):
    """Slow midpoint calculation in original pixels, including boundary rules."""
    width = 5 if scale == 2 else 7
    n = width * 4 // scale
    start_y = (row - width//2)*4
    start_x = (col - width//2)*4
    dy, dx = lag_y*scale//2, lag_x*scale//2
    h, w = residual.shape
    dot = 0.
    aa = bb = n*n*(floor / scale)**2
    for y in range(start_y, start_y+4*width, scale):
        for x in range(start_x, start_x+4*width, scale):
            if (y < abs(dy) or y+scale+abs(dy) > h or
                    x < abs(dx) or x+scale+abs(dx) > w):
                continue
            a = float(residual[y-dy:y-dy+scale, x-dx:x-dx+scale].mean())
            b = float(residual[y+dy:y+dy+scale, x+dx:x+dx+scale].mean())
            dot += a*b
            aa += a*a
            bb += b*b
    return dot/(aa*bb)**.5


class SparseTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(72)

    def test_midpoints_and_no_wrap_on_partial_windows(self):
        module = SparseCorrelation(lags=[2, 3], noise_floor=.01)
        x = torch.rand(1, 1, 47, 51, generator=self.generator)
        high, cues = module(x)
        self.assertEqual(cues.shape, (1, 17, 12, 13))
        self.assertEqual(module.channels, 17)
        def mean15(t):
            return F.avg_pool2d(t, 15, 1, 7, count_include_pad=False)
        r = x - mean15(x)
        power = mean15(r.square())
        torch.testing.assert_close(high, r/(power+.0001).sqrt(), atol=6e-6, rtol=1e-5)
        expected = F.avg_pool2d(power/(power+.0001), 4, 4, ceil_mode=True)
        torch.testing.assert_close(cues[:, :1], expected)
        for i, scale in enumerate((2, 4)):
            for k, (dy, dx) in enumerate(module.offsets):
                for y, z in [(0, 0), (5, 6), (11, 12), (9, 1)]:
                    actual = cues[0, 1+8*i+k, y, z].item()
                    self.assertAlmostEqual(actual, reference(r[0, 0], y, z, scale, dy, dx, .01),
                                           delta=1e-5, msg=f'{scale=} {dy=} {dx=} {y=} {z=}')

    def test_doublet_direction_and_scale(self):
        module = SparseCorrelation()
        x = torch.rand(4, 1, 124, 152, generator=self.generator)
        # Create source pairs without wrapping the texture at image boundaries.
        for dy, dx, direction, scale in [(0, 5, 0, 2), (5, 0, 1, 2), (5, 5, 2, 2),
                                         (5, -5, 3, 2), (0, 10, 0, 4)]:
            def shifted(y, z):
                return x[:, :, 10+y:114+y, 10+z:142+z]
            image = .5*(shifted(-dy, -dx) + shifted(dy, dx))
            for texture in (image, .25*image+.375):
                _, cues = module(texture)
                means = cues[:, 1:, 5:-5, 5:-5].mean((0, 2, 3))
                self.assertEqual(means.argmax().item(), (16 if scale == 4 else 0) + 8 + direction)
                self.assertGreater(means.max().item(), .32)

    def test_constant_dark_and_odd_shapes(self):
        module = SparseCorrelation()
        for h, w in ((1, 1), (1, 23), (2, 3), (17, 1), (4, 9), (103, 81)):
            x = torch.full((2, 1, h, w), .5)
            high, cues = module(x)
            self.assertEqual(high.shape, x.shape)
            self.assertEqual(cues.shape, (2, 33, (h+3)//4, (w+3)//4))
            self.assertEqual(high.abs().max().item(), 0)
            self.assertEqual(cues.abs().max().item(), 0)
        x = torch.randn(1, 1, 41, 45, generator=self.generator)*.0001
        _, cues = module(x)
        self.assertLess(cues.abs().max().item(), .005)

    def test_precision_and_gradient(self):
        module = SparseCorrelation()
        x = torch.rand(2, 1, 49, 52, generator=self.generator, requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            h, cues = module(x)
        self.assertEqual(h.dtype, torch.float32)
        self.assertEqual(cues.dtype, torch.float32)
        self.assertTrue((cues.abs() <= 1.00001).all())
        cues[:, 1:].square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().max().item(), 0.)
        self.assertFalse(module.state_dict())

    def test_invalid_configuration(self):
        for lags in ((), (2, 2), [3.5], [True], (3, -4), (0,), 'a'):
            with self.assertRaisesRegex(ValueError, 'lags'):
                SparseCorrelation(lags=lags)
        for noise in (0., False, float('nan'), float('inf'), -.1):
            with self.assertRaisesRegex(ValueError, 'noise_floor'):
                SparseCorrelation(noise_floor=noise)
        with self.assertRaisesRegex(ValueError, 'measurement'):
            SparseCorrelation()(torch.zeros(2, 3, 5, 7))


if __name__ == '__main__':
    unittest.main()
