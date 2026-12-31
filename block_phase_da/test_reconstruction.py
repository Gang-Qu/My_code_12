"""Real ViT-S and DPT computations, with random weights for reproducible plumbing checks."""
import unittest
from unittest.mock import patch

import torch

from metrics import loss_terms
from model import DepthModel
from settings import SETTINGS as BASE
from .geometry import BlockPhase
from .reconstruction import _blend, _restore_levels, _window_indices, decode_plan, forward_stages


CFG = dict(block_hw=[28,28], grid_xy=[2,2], decode_hw=[42,56], decode_overlap_hw=[14,14],
           phase_micro_batch=2, decode_micro_batch=2, checkpoint_activations=True)


class TestReconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            arch = dict(BASE, depth_backend='da', encoder='vits', spatial_mode='tiles',
                        metric_max_depth=9., da_model_type='metric', use_coordinate_prior=True,
                        attention_backend='sdpa', use_refiner=False, checkpoint_da_activations=False,
                        freeze_encoder=False, freeze_depth=False)
            cls.net = DepthModel(arch, load_pretrained=False)
            torch.nn.init.normal_(cls.net.coord_embed.weight, std=.001)
            cls.y = torch.rand(60, 82)

    @classmethod
    def tearDownClass(cls):
        del cls.net
        torch.set_num_threads(cls.old_threads)

    @torch.no_grad()
    def test_stage1_matches_da_and_shared_encode(self):
        net = self.net.eval()
        plan = BlockPhase(self.y.shape, CFG['block_hw'], CFG['grid_xy'])
        pos, sensor = (12, 13), (108, 136)
        expected = net.predict_parts(plan.gather(self.y, plan.active),
                                     plan.coords(plan.active, pos, 'cpu'), sensor)
        dino = net.da.pretrained
        with patch.object(dino, 'get_intermediate_layers', wraps=dino.get_intermediate_layers) as enc:
            z = forward_stages(net, self.y, pos, sensor, CFG, (1, 2))
            self.assertEqual(enc.call_count, 2)
        torch.testing.assert_close(z[1], plan.restore(expected), rtol=1e-5, atol=2e-5)
        for stage in (1, 2):
            single = forward_stages(net, self.y, pos, sensor, CFG, (stage,))
            torch.testing.assert_close(single[stage], z[stage])
        self.assertGreater((z[1]-z[2]).abs().max().item(), 1e-5)

    @torch.no_grad()
    def test_no_interleave_matches_native_tiles(self):
        y = self.y[:56, :56]
        c = dict(CFG, grid_xy=[1, 1], decode_hw=[112,112])
        expected = self.net.eval().forward_tiles(y[None], [(9, 8)], (70, 110))[0]
        z = forward_stages(self.net, y, (9, 8), (70, 110), c, [1, 2])
        for value in z.values():
            torch.testing.assert_close(value, expected)

    def test_physical_neighbors_and_overlap_add(self):
        plan = BlockPhase((97, 181), [28, 42], [4, 5])
        ids = plan.token_indices(plan.active, 'cpu')
        groups = [tuple(chunk[..., None] + level * 1000 for level in range(4))
                  for chunk in ids.split(3)]
        layout = decode_plan(plan.token_hw, dict(CFG, decode_overlap_hw=[28, 42]))
        idx = _window_indices(layout, 'cpu')
        th, tw = plan.token_hw
        for i, level in enumerate(_restore_levels(plan, groups, 'cpu')):
            torch.testing.assert_close(level.flatten(), torch.arange(th*tw)+i*1000)
            crops = level[idx].reshape(-1, *layout['tile_hw']).float()
            self.assertTrue((crops[:,:,1:]-crops[:,:,:-1] == 1).all())
            self.assertTrue((crops[:,1:]-crops[:,:-1] == tw).all())
            full = _blend(crops.repeat_interleave(14,1).repeat_interleave(14,2), layout)
            torch.testing.assert_close(full[::14,::14], level.view(th,tw).float())

    def test_true_gradient_loss_excludes_artificial_edges(self):
        # Constant error inside each 28 px block, progressing with true x.
        plan = BlockPhase((56,112), [28,28], [2,2])
        gt = torch.ones(plan.hw)
        pred = gt + torch.arange(112)[None,:] // 28
        packed = plan.gather(pred, plan.active)
        unpacked = plan.restore(packed)
        terms = loss_terms(unpacked[None], gt[None], torch.ones_like(gt[None], dtype=torch.bool),
                           dict(depth_l1_weight=1.,depth_edge_weight=.1))
        self.assertAlmostEqual(terms['depth_edge'].item(), 3*56/(55*112+56*111), places=7)

    def test_checkpoint_backward(self):
        net = self.net.train()
        for s in (1,2):
            net.zero_grad(set_to_none=True)
            z = forward_stages(net, self.y, (7,1), (90,100), CFG, [s])[s]
            z.mean().backward()
            for p in (net.da.pretrained.patch_embed.proj.weight, net.coord_embed.weight,
                      net.da.depth_head.projects[0].weight):
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(), 0)
        net.zero_grad(set_to_none=True)
