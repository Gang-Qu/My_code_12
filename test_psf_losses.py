import unittest

import torch
import torch.nn.functional as F

from psf_losses import corr_losses, texture_consistency, validate_corr_losses


class CorrelationSupervisionTests(unittest.TestCase):
    def setUp(self):
        self.c = dict(depth_min=1., depth_max=5., psf_flat_threshold_m=.02)

    def test_soft_bins_match_dense_reference_odd_masked_mixed_cells(self):
        rng = torch.Generator().manual_seed(21)
        gt = 1 + 4 * torch.rand(2, 5, 7, generator=rng)
        valid = torch.rand(gt.shape, generator=rng) > .35
        # Same 4x4 cell includes both endpoints, with one fractional label.
        gt[0, 0, :3] = torch.tensor([1., 5., 3.5])
        valid[0, 0, :3] = True
        gt[~valid] = float('nan')
        logits = torch.randn(2, 5, 2, 2, generator=rng, requires_grad=True)
        aux = dict(logits=logits, coarse_m=torch.zeros(2, 2, 2))
        loss = corr_losses(gt, gt, valid, aux, self.c)['bin_ce']
        # Dense reference is only used for these tiny fixtures.
        scores = F.interpolate(logits, scale_factor=4, mode='nearest')[:, :, :5, :7]
        centres = torch.arange(1., 6.)
        truth = (1 - (gt[valid][:, None] - centres).abs()).clamp_min(0)
        ref = F.cross_entropy(scores.movedim(1, -1)[valid], truth)
        torch.testing.assert_close(loss, ref)
        actual = torch.autograd.grad(loss, logits)[0]
        expected = torch.autograd.grad(ref, logits)[0]
        torch.testing.assert_close(actual, expected)

    def test_coarse_means_weighted_by_valid_native_area(self):
        gt = torch.full((1, 5, 17), float('nan'))
        gt[0, 0, :5] = 2.
        gt[0, -1, -1] = 5.
        valid = gt.isfinite()
        coarse = torch.ones(1, 2, 5)
        coarse[0, 0, 0] = 2.5
        coarse[0, -1, -1] = 4.
        coarse.requires_grad_()
        aux = dict(logits=torch.zeros(1, 3, 2, 5), coarse_m=coarse)
        loss = corr_losses(gt, gt, valid, aux, self.c)['multiscale_l1']
        # 4x4 signed error masses [+2,-1,-1] form 16x16 masses [+1,-1].
        self.assertAlmostEqual(loss.item(), .5 * ((2+1+1)/6 + (1+1)/6))
        loss.backward()
        expected = torch.zeros_like(coarse)
        expected[0, 0, 0] = 4./6
        expected[0, -1, -1] = -1./6
        torch.testing.assert_close(coarse.grad, expected)

    def test_slope_preserved_and_real_step_excluded_from_flat_term(self):
        gt = torch.tensor([[[1.5, 1.505, 1.51, 1.51, 4., 4., 4., 4.]]])
        valid = torch.ones_like(gt, dtype=torch.bool)
        aux = dict(logits=torch.zeros(1, 3, 1, 2), coarse_m=torch.zeros(1, 1, 2))
        self.assertEqual(corr_losses(gt, gt, valid, aux, self.c)['flat_l1'].item(), 0)
        pred = gt.clone()
        pred[:, :, 4:] += .5
        self.assertEqual(corr_losses(pred, gt, valid, aux, self.c)['flat_l1'].item(), 0)
        pred[:, :, -1] += .4
        pred.requires_grad_()
        flat = corr_losses(pred, gt, valid, aux, self.c)['flat_l1']
        self.assertAlmostEqual(flat.item(), .1, places=6)
        flat.backward()
        self.assertGreater(pred.grad[0, 0, -1].item(), 0.)
        self.assertEqual(pred.grad[0, 0, 4].item(), 0.)

    def test_empty_masks_and_invalid_auxiliary_cells(self):
        gt = torch.tensor([[[float('nan'), float('inf'), .1, 99.]]])
        valid = torch.ones_like(gt, dtype=torch.bool)
        pred = gt.clone().requires_grad_()
        aux = dict(logits=torch.full((1, 3, 1, 1), float('nan'), requires_grad=True),
                   coarse_m=torch.full((1, 1, 1), float('nan'), requires_grad=True))
        terms = corr_losses(pred, gt, valid, aux, self.c)
        self.assertTrue(all(value.item() == 0. for value in terms.values()))
        sum(terms.values()).backward()
        for t in (pred, aux['logits'], aux['coarse_m']):
            torch.testing.assert_close(t.grad, torch.zeros_like(t))

    def test_mixed_precision_and_same_depth_texture_mask(self):
        a = torch.tensor([[[2., 4., float('nan')]]], requires_grad=True)
        b = torch.tensor([[[1., 5., 3.]]], requires_grad=True)
        valid = a.isfinite()
        loss = texture_consistency(a, b, valid)
        self.assertEqual(loss.item(), 1.)
        loss.backward()
        torch.testing.assert_close(a.grad, torch.tensor([[[.5, -.5, 0.]]]))
        torch.testing.assert_close(a.grad, -b.grad)
        self.assertEqual(texture_consistency(a, b, ~torch.ones_like(valid)).item(), 0.)
        logits = torch.tensor([[[[100.]], [[-100.]]]], dtype=torch.float16, requires_grad=True)
        coarse = torch.full((1, 1, 1), 1., dtype=torch.float16, requires_grad=True)
        terms = corr_losses(a, b, valid, dict(logits=logits, coarse_m=coarse), self.c)
        self.assertEqual(terms['bin_ce'].item(), 100.)
        self.assertTrue(all(v.dtype == torch.float32 for v in terms.values()))
        sum(terms.values()).backward()
        self.assertTrue(logits.grad.isfinite().all() and coarse.grad.isfinite().all())

    def test_configuration_and_shape_guards(self):
        validate_corr_losses(self.c)
        for key in ('psf_flat_threshold_m', 'psf_flat_weight', 'psf_multiscale_weight',
                    'psf_bin_weight', 'psf_texture_weight'):
            for bad in (-1, float('nan'), float('inf'), 'False', True):
                with self.assertRaisesRegex(ValueError, key):
                    validate_corr_losses(dict(self.c, **{key: bad}))
        with self.assertRaisesRegex(ValueError, 'depth_min'):
            validate_corr_losses(dict(self.c, depth_min=5.))
        gt = torch.ones(2, 5, 7)
        with self.assertRaisesRegex(ValueError, 'logits'):
            corr_losses(gt, gt, gt.bool(), dict(logits=torch.zeros(2, 1, 2, 2),
                                               coarse_m=torch.ones(2, 2, 2)), self.c)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            texture_consistency(gt, gt, gt)


if __name__ == '__main__':
    unittest.main()
