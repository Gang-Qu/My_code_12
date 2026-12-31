"""Native-resolution ViT-S tests. No checkpoints, network downloads or GPU required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model import DepthModel
from settings import SETTINGS
from tile_inference import tile_plan, tiled_predict
from tiles_global_reference.network import ReferenceTiles, predict
from tiles_region_joint.network import GrayTiles, lattice, predict as joint_predict
from tiles_region_joint.run_tiles import SETTINGS as GRAY


class ReferenceNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.y = torch.rand(37, 65, generator=torch.Generator().manual_seed(41))
        cls.valid = torch.ones_like(cls.y, dtype=torch.bool)
        cls.valid[2:10, 21:29] = False
        cls.origin, cls.sensor = (13, 29), (101, 201)
        cls.frame = dict(y=cls.y, measurement_valid=cls.valid,
                         origin_yx=cls.origin, sensor_hw=cls.sensor)

    def build(self, pipeline):
        c = dict(SETTINGS, **GRAY)
        c.update(device='cpu', precision='float32', spatial_mode='tiles', depth_backend='da',
                 encoder='vits', da_model_type='metric', metric_max_depth=9.,
                 attention_backend='sdpa', checkpoint_da_activations=False,
                 use_coordinate_prior=True, use_global_depth=False, use_refiner=False,
                 tile_hw=[27, 36], overlap_hw=[8, 12], tile_bias_strength=0.,
                 tile_micro_batch=2, inference_batch_size=2, hops=[1, 2, 1],
                 train_tiles='frozen', train_joint_head=True, checkpoint_tiles=True,
                 pipeline=pipeline, report_tile_consistency=True, use_references=True,
                 reference_grid_hw=[2, 3], reference_patch_hw=[20, 20],
                 reference_width=32, reference_heads=4, reference_layers=[6, 9, 12])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(812)
            tiles = DepthModel(c, load_pretrained=False)
            with torch.no_grad():
                tiles.coord_embed.weight.normal_(std=.01)
            base = GrayTiles(tiles, c) if pipeline == 'joint' else tiles
            return ReferenceTiles(base, c)

    def check_hooks(self, net):
        for name, module in net.tiles.named_modules():
            self.assertFalse(module._forward_hooks, name)

    @torch.no_grad()
    def test_legacy_zero_gate_and_ablation(self):
        for pipeline in ('tiles', 'joint'):
            with self.subTest(pipeline=pipeline):
                net = self.build(pipeline).eval()
                c = net.c
                if net.joint:
                    old = joint_predict(net.base, self.y, self.valid, self.origin, self.sensor)[0]
                    expected = old['E']
                else:
                    expected = tiled_predict(net.tiles, self.y, c, self.origin, self.sensor).numpy()
                with patch.object(net.encoder, 'forward', wraps=net.encoder.forward) as encode:
                    depth, _, controls = predict(net, self.frame, c, 'cpu', controls=True)
                    encode.assert_called_once()
                np.testing.assert_array_equal(depth, expected)
                if net.joint:
                    for key in 'ABCDE':
                        np.testing.assert_array_equal(controls[0][key], old[key])
                for layer in net.cross.values():
                    layer.gate.fill_(.25)
                changed = predict(net, self.frame, c, 'cpu')[0]
                self.assertGreater(np.max(np.abs(changed - expected)), 1.e-6)
                with patch.object(net.encoder, 'forward', side_effect=AssertionError):
                    disabled = predict(net, self.frame, c, 'cpu', enabled=False)[0]
                np.testing.assert_array_equal(disabled, expected)
                self.check_hooks(net)

    def test_frozen_da_gradients_and_recomputation(self):
        for pipeline in ('tiles', 'joint'):
            with self.subTest(pipeline=pipeline):
                net = self.build(pipeline).train()
                self.assertFalse(net.tiles.da.training)
                self.assertFalse(any(p.requires_grad for p in net.tiles.parameters()))
                plan = tile_plan(self.y.shape, net.c)
                starts, edges = lattice(plan['starts_y'], plan['starts_x'])
                self.assertGreater(len(starts), net.c['tile_micro_batch'])

                def step(recompute):
                    net.zero_grad(set_to_none=True)
                    net.c['checkpoint_tiles'] = recompute
                    first = net.cross['6']
                    with patch.object(first, 'forward', wraps=first.forward) as inject:
                        z, *_ = net(self.y, self.valid, self.origin, self.sensor, starts, edges, seed=72)
                        count = inject.call_count
                        self.assertGreater(count, 0)
                        self.check_hooks(net)
                        z.square().mean().backward()
                        if recompute:
                            self.assertGreater(inject.call_count, count)
                        else:
                            self.assertEqual(inject.call_count, count)
                    self.check_hooks(net)
                    self.assertTrue(all(p.grad is None for p in net.tiles.parameters()))
                    for layer in net.cross.values():
                        grad = layer.gate.grad
                        self.assertTrue(torch.isfinite(grad).all())
                        self.assertGreater(grad.abs().max().item(), 0.)
                    return net.encoder.spatial[0].weight.grad.clone()

                # A zero gate initially blocks gradients to patch features, not to the gate.
                self.assertEqual(step(True).count_nonzero().item(), 0)
                torch.optim.Adam([layer.gate for layer in net.cross.values()], lr=.01).step()
                grad = step(False)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().max().item(), 0.)
                torch.testing.assert_close(step(True), grad)

    @torch.no_grad()
    def test_empty_memory_and_exception_cleanup(self):
        net = self.build('joint').eval()
        for layer in net.cross.values():
            layer.gate.fill_(.5)
        with patch.object(net.cross['9'], 'forward', side_effect=RuntimeError('test failure')):
            with self.assertRaisesRegex(RuntimeError, 'test failure'):
                predict(net, self.frame, net.c, 'cpu')
        self.check_hooks(net)
        empty = dict(self.frame, measurement_valid=torch.zeros_like(self.valid))
        result = predict(net, empty, net.c, 'cpu')[0]
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(result, predict(net, empty, net.c, 'cpu', enabled=False)[0])
        self.check_hooks(net)


if __name__ == '__main__':
    unittest.main()
