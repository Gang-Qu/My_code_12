"""Stage 2 subset selection, sparse fusion and the full-image inference contract."""
import unittest

import numpy as np
import torch

from metrics import loss_terms
from .geometry import BlockPhase
from .local_decode import blend_selected, select_windows
from .reconstruction import (_blend, _window_indices, decode_plan, forward_stages,
                             predict_stages, _restore_levels)
from .run_block_phase import SETTINGS, _device, _validate


class LocalWindowTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.cfg = dict(SETTINGS, block_hw=[14,14], grid_xy=[2,2],
                        decode_hw=[56,70], decode_overlap_hw=[28,28],
                        phase_micro_batch=2, decode_micro_batch=2, device='cpu')
        _device(self.cfg)
        self.hw = 119, 175
        self.plan = BlockPhase(self.hw, [14,14], [2,2], grouped=True)
        self.layout = decode_plan(self.plan.token_hw, self.cfg)
        self.total = np.prod(self.layout['grid_hw']).item()

    def test_reproducible_selection_with_neighbors_and_holes(self):
        mask = np.ones(self.hw, bool)
        picks = [select_windows(mask, self.layout, 3, 42, epoch, 7) for epoch in range(12)]
        self.assertGreater(len(set(picks)), 1)
        nx = self.layout['grid_hw'][1]
        for i, p in enumerate(picks):
            self.assertEqual(p, select_windows(mask, self.layout, 3, 42, i, 7))
            self.assertEqual(len(set(p)), 3)
            self.assertTrue(any(a+nx in p or (a%nx+1<nx and a+1 in p) for a in p))
        mask[:] = False
        with self.assertRaisesRegex(ValueError, 'valid'):
            select_windows(mask, self.layout, 3, 0, 1, 1)
        mask[-1,-1] = True
        self.assertEqual(select_windows(mask, self.layout, 99, 0, 1, 1), (self.total-1,))
        mask[0,0] = True
        self.assertEqual(select_windows(mask, self.layout, 4, 0, 1, 1), (0,self.total-1))

    def test_single_window_exact_support_and_small_corner_weights(self):
        layout = decode_plan((263,393), SETTINGS)
        h, w = SETTINGS['decode_hw']
        ids = (9,)
        idx = _window_indices(layout, 'cpu', ids)
        # Use a smaller canvas while keeping the real layout's interior cosine ramps.
        iy, ix = divmod(ids[0], len(layout['starts_x']))
        top, left = layout['starts_y'][iy]*14, layout['starts_x'][ix]*14
        layout = dict(layout, padded_hw=[h//14,w//14])
        idx = torch.arange(h*w//196).reshape_as(idx)
        z, ok = blend_selected(torch.full((1,h,w), 3.25), layout, ids, idx, (h,w))
        self.assertTrue(ok.all() and min(top,left)>0)
        torch.testing.assert_close(z, torch.full_like(z, 3.25))

    def test_sparse_blend_and_gradients_match_dense_reference(self):
        # Compare to a separate separable full-grid algorithm with unused weights zeroed.
        ids = (0, 1, self.total-1)
        index = _window_indices(self.layout, 'cpu', ids)
        windows = torch.rand((len(ids),56,70),requires_grad=True)
        z, coverage = blend_selected(windows, self.layout, ids, index, self.hw)
        self.assertTrue(coverage.any() and not coverage.all())
        base = torch.zeros((self.total,56,70))
        weights = base.clone()
        weights[list(ids)] = 1.
        base[list(ids)] = windows
        h,w = self.hw
        denom = _blend(weights, self.layout)[:h,:w]
        ref = _blend(base, self.layout)[:h,:w] / denom.masked_fill(denom==0, 1.)
        torch.testing.assert_close(z,ref)
        self.assertTrue(torch.equal(coverage, denom>0))
        gt = torch.rand(self.hw) + 1.
        def loss(value, truth):
            return loss_terms(value[None], truth[None], coverage[None], self.cfg)['loss']
        a = loss(z, gt.masked_fill(~coverage, float('nan')))
        b = loss(ref, gt)
        torch.testing.assert_close(a,b)
        ga = torch.autograd.grad(a, windows)[0]
        gb = torch.autograd.grad(b, windows)[0]
        torch.testing.assert_close(ga,gb)
        self.assertTrue(torch.isfinite(ga).all())

    def test_reordered_window_tokens_and_legacy_layout(self):
        for grouped in (False, True):
            plan = BlockPhase(self.hw, [14,14], [2,2], grouped=grouped)
            src = plan.token_indices(plan.active, 'cpu')
            chunks = [tuple(x[...,None] + level*1000 for level in range(4)) for x in src.split(2)]
            idx = _window_indices(self.layout, 'cpu', (2,0,self.total-1))
            levels = _restore_levels(plan, chunks, 'cpu', idx)
            for i, level in enumerate(levels):
                torch.testing.assert_close(level.flatten(), idx.flatten()+i*1000)

    def test_validation(self):
        self.assertEqual(self.cfg['precision'], 'float32')
        for k, v in (('grouped_sampling',1),('random_local_decode','False'),
                     ('train_decode_windows',0),('train_decode_windows',True)):
            with self.assertRaisesRegex(ValueError,k):
                _validate(dict(self.cfg, **{k:v}))

    def test_real_da_counts_and_update(self):
        from model import DepthModel
        from settings import SETTINGS as BASE
        arch = dict(BASE, encoder='vits', depth_backend='da', spatial_mode='tiles',
                    use_coordinate_prior=True, use_refiner=False, freeze_encoder=False,
                    freeze_da=False, checkpoint_da_activations=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(28)
            net = DepthModel(arch, load_pretrained=False).train()
        counts = [0,0]
        def increment(i):
            def hook(module,args):
                counts[i] += len(args[0])
            return hook
        net.da.pretrained.patch_embed.register_forward_pre_hook(increment(0))
        net.da.depth_head.projects[0].register_forward_pre_hook(increment(1))
        y = torch.rand(self.hw)
        opt = torch.optim.SGD(net.parameters(), lr=1.e-5)
        param = net.da.depth_head.projects[0].weight
        initial = param.detach().clone()
        result = forward_stages(net,y,(0,0),self.hw,self.cfg,[2],train_windows=(0,1,2))
        self.assertEqual(counts, [4,3])
        ok = result['train_coverage']
        loss = loss_terms(result[2][None], torch.ones_like(y[None]), ok[None], self.cfg)['loss']
        loss.backward()
        for p in (net.da.pretrained.patch_embed.proj.weight, net.coord_embed.weight, param):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
        opt.step()
        self.assertFalse(torch.equal(param,initial))
        counts[:]=[0,0]
        frame = dict(y=y.numpy(),origin_yx=(0,0),sensor_hw=self.hw)
        z = predict_stages(net,frame,self.cfg,torch.device('cpu'),[2])[2]
        self.assertEqual(counts,[4,self.total])
        self.assertTrue(np.isfinite(z).all() and (z>0).all() and z.shape==self.hw)
        with self.assertRaisesRegex(ValueError,'training'):
            forward_stages(net,y,(0,0),self.hw,self.cfg,[2],train_windows=(0,))
        with torch.no_grad():
            all_windows = forward_stages(net.train(),y,(0,0),self.hw,self.cfg,[2],
                                         train_windows=tuple(range(self.total)))
            self.assertNotIn('train_coverage',all_windows)
            np.testing.assert_allclose(all_windows[2].numpy(), z, atol=1.e-5, rtol=1.e-5)
