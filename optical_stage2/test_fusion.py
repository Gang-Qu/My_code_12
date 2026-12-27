"""Full ROI gradients, depth targets and native geometry. No external data."""
import torch
import unittest

from fusion import SceneFusion, objective, window_rmse
from run_stage2 import SETTINGS


class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(140)
        self.c = dict(SETTINGS, stride=16)
        self.net = SceneFusion(self.c, 32, [1., 2., 5., 8.], 32)
        self.y = torch.rand(1,1,79,115)
        self.mask = torch.ones_like(self.y, dtype=torch.bool)
        self.da = torch.full((1,1,32,51), 4.)
        self.features = torch.randn(1,32,32,51)
        self.optical = torch.zeros(1,6,5,8)
        self.optical[:, 1] = 9.
        self.optical[:, -2:] = .1
        self.inputs = (self.y, self.mask, self.da, self.features, self.optical)

    def test_native_shapes_gate_no_input_and_ablation(self):
        probe = self.net(*self.inputs)
        self.assertEqual(probe['depth'].shape, self.y.shape)
        self.assertTrue((probe['depth'] < probe['base']).all())
        ab = self.net(*self.inputs, disable_optics=True)
        torch.testing.assert_close(probe['base'], ab['depth'], rtol=0, atol=0)
        self.mask.zero_()
        no_meas = self.net(*self.inputs)
        torch.testing.assert_close(no_meas['base'], no_meas['depth'], rtol=0, atol=0)
        self.mask.fill_(True)
        self.optical[:, -2].zero_()
        flat = self.net(*self.inputs)
        torch.testing.assert_close(flat['depth'], flat['base'], rtol=0, atol=0)

    def test_uniform_far_depth_and_mixed_window(self):
        gt = torch.full((1,1,256,320), 8.8)
        valid = torch.ones_like(gt, dtype=torch.bool)
        local = torch.full((1,1,4,5), 8.8)
        mass, error = window_rmse(gt, valid, local, 128,64)
        self.assertLess(float(error.max()), 1.e-5)
        self.assertEqual(float(mass[0,0,0,0]), .75**2)
        gt[..., :128] = 2.8
        _, error = window_rmse(gt, valid, local, 128,64)
        self.assertAlmostEqual(float(error[0,0,2,1]), 6*.75**.5, places=5)
        valid[..., :128] = False
        gt[~valid] = float('nan')
        _, error = window_rmse(gt, valid, local, 128,64)
        self.assertLess(float(error[0,0,2,1]), 1.e-5)

    def test_gradient_and_tiny_fit(self):
        gt = 2.2 + 1.*(self.y > .6)
        valid = self.mask.clone()
        valid[:, :, :11] = False
        gt[~valid] = float('nan')
        optimizer = torch.optim.Adam(self.net.parameters(), lr=.001)
        values = []
        for i in range(12):
            optimizer.zero_grad(set_to_none=True)
            out = self.net(*self.inputs)
            terms = objective(self.net, out, gt, valid, self.c)
            terms['loss'].backward()
            if i == 1:
                for name in ('gate','evidence','flow','detail','context','scene','native','base_adjust'):
                    gradients = [p.grad for p in getattr(self.net,name).parameters()]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                    self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0., name)
            optimizer.step()
            values.append(float(terms['loss']))
        self.assertLess(values[-1], values[0])
        self.assertTrue(torch.isfinite(out['depth']).all())
        torch.testing.assert_close(self.net(*self.inputs, disable_optics=True)['depth'],
                                   self.net(*self.inputs)['base'], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
