"""Run directly, or with python -m unittest block_phase_da.test_geometry."""
import json
import unittest

import torch

if __package__:
    from .geometry import BlockPhase
else:
    from geometry import BlockPhase


class BlockPhaseTests(unittest.TestCase):
    def test_sensor_size_round_trip(self):
        g = BlockPhase([3672, 5496], [56, 56], [9, 6])
        self.assertEqual(g.part_hw, (616, 616))
        self.assertEqual(g.padded_hw, (3696, 5544))
        self.assertEqual(g.token_hw, (263, 393))
        self.assertEqual(g.active, list(range(54)))
        self.assertEqual(json.loads(json.dumps(g.summary()))['pad_bottom_right'], [24, 48])
        a = torch.arange(3672 * 5496, dtype=torch.int32).reshape(g.hw)
        parts = g.gather(a, g.active)
        self.assertTrue(torch.equal(g.restore(parts), a))
        del parts
        tokens = g.token_indices(g.active, 'cpu')
        self.assertTrue(torch.equal(tokens[tokens >= 0].sort().values, torch.arange(263 * 393)))

    def test_grouped_full_sensor(self):
        plan = BlockPhase((3672, 5496), (56, 56), (9, 6), grouped=True)
        info = plan.summary()
        self.assertEqual(info['group_sizes_yx'], [[2, 2, 3, 2, 2]] * 2)
        self.assertEqual(info['phase0_block_indices_yx'],
                         [[0, 1, 12, 13, 24, 25, 26, 42, 43, 54, 55],
                          [0, 1, 18, 19, 36, 37, 38, 63, 64, 81, 82]])
        self.assertEqual(info['adjacent_block_fraction_yx'], [.6, .6])
        self.assertEqual(plan.part_hw, (616, 616))
        self.assertEqual(plan.active, list(range(54)))
        src = torch.arange(3672 * 5496, dtype=torch.int32).reshape(plan.hw)
        phase = plan.gather(src, plan.active)
        self.assertTrue(torch.equal(plan.restore(phase), src))
        self.assertTrue(torch.equal(phase[0, :112, :112], src[:112, :112]))
        del src, phase
        ids = plan.token_indices(plan.active, 'cpu')
        self.assertTrue(torch.equal(ids[ids >= 0].sort().values, torch.arange(263 * 393)))

    def test_grouped_partial_axes_and_origins(self):
        for hw, block, grid in [((97, 141), (28, 28), (4, 3)),   # final group shorter in both axes
                                ((29, 15), (28, 14), (5, 4)),    # inactive phases
                                ((211, 331), (14, 42), (3, 2)),  # unequal rectangular groups
                                ((87, 65), (14, 28), (1, 1)), ((1, 1), (14, 14), (2, 3))]:
            with self.subTest(hw=hw, block=block, grid=grid):
                g = BlockPhase(hw, block, grid, grouped=True)
                regular = BlockPhase(hw, block, grid)
                self.assertEqual(g.active, regular.active)
                self.assertEqual(g.part_hw, regular.part_hw)
                for rows, old_rows, n in zip((g.y_blocks, g.x_blocks),
                                             (regular.y_blocks, regular.x_blocks), g.real_blocks_hw):
                    counts = lambda r: [sum(b < n for b in phase) for phase in r]
                    self.assertEqual(counts(rows), counts(old_rows))
                all_ids = torch.arange(g.count)
                plane = torch.arange(hw[0]*hw[1]).reshape(hw)
                parts = g.gather(plane, all_ids)
                valid = g.gather(torch.ones(hw, dtype=torch.bool), all_ids)
                self.assertEqual(valid.flatten(1).any(1).nonzero().flatten().tolist(), g.active)
                self.assertTrue(torch.equal(g.restore(parts), plane))
                xy = g.coords(all_ids, (7, 19), 'cpu')
                self.assertTrue((xy[~valid] == -1).all())
                yy, xx = xy[valid].unbind(1)
                self.assertTrue(torch.equal(parts[valid], (yy-7)*hw[1]+xx-19))
                y, x = xy[:, ::14, ::14, :].unbind(-1)
                expected = ((y-7)//14*g.token_hw[1] + (x-19)//14).masked_fill(y < 0, -1)
                self.assertTrue(torch.equal(g.token_indices(all_ids, 'cpu'), expected.flatten(1)))
                self.assertEqual(g.coords([], (0, 0), 'cpu').shape, (0, *g.part_hw, 2))

    def test_rectangular_blocks_sparse_order_and_padding(self):
        g = BlockPhase((73, 177), (14, 28), (3, 2))
        plane = torch.arange(73 * 177).reshape(g.hw)
        ids = (5, 0, 3, 5)
        expected = torch.zeros(len(ids), *g.part_hw, dtype=plane.dtype)
        for k, phase in enumerate(ids):
            py, px = divmod(phase, 3)
            for i, y in enumerate(range(14 * py, 73, 28)):
                for j, x in enumerate(range(28 * px, 177, 84)):
                    block = plane[y:y+14, x:x+28]
                    h, w = block.shape
                    expected[k, i*14:i*14+h, j*28:j*28+w] = block
        self.assertTrue(torch.equal(g.gather(plane, ids), expected))
        self.assertTrue(torch.equal(g.restore(g.gather(plane, range(g.count))), plane))

    def test_sparse_validity_absolute_coords_and_tokens(self):
        g = BlockPhase((29, 15), (28, 14), (5, 4))
        self.assertEqual(g.active, [0, 1, 5, 6])
        ids = torch.tensor([6, 5, 19, 1, 0], dtype=torch.int32)
        coords = g.coords(ids, (19, 32), 'cpu')
        self.assertEqual(coords.dtype, torch.long)
        self.assertEqual(coords[0, 0, 0].tolist(), [47, 46])
        valid = g.gather(torch.ones(g.hw, dtype=torch.bool), ids)
        self.assertEqual(valid.dtype, torch.bool)
        self.assertEqual(int(valid.sum()), 29 * 15)
        self.assertTrue((coords[~valid] == -1).all())
        self.assertTrue(torch.equal(valid, (coords >= 0).all(dim=-1)))
        self.assertEqual(g.token_indices(ids, 'cpu').tolist(),
                         [[5, -1], [4, -1], [-1, -1], [1, 3], [0, 2]])
        self.assertEqual(g.gather(torch.ones(g.hw), []).shape, (0, 28, 14))

    def test_gradient(self):
        for grouped in (False, True):
            g = BlockPhase((125, 199), (28, 42), (2, 2), grouped=grouped)
            plane = torch.randn(g.hw, requires_grad=True)
            parts = g.gather(plane, g.active)
            parts.retain_grad()
            w = torch.randn_like(plane)
            (g.restore(parts) * w).sum().backward()
            self.assertTrue(torch.equal(plane.grad, w))
            self.assertTrue(torch.equal(parts.grad, g.gather(w, g.active)))

    def test_invalid_settings_and_inputs(self):
        for bad in ((0, 14), (15, 14), (14, 14.0)):
            with self.assertRaisesRegex(ValueError, 'block_hw'):
                BlockPhase((27, 49), bad, (2, 3))
        with self.assertRaisesRegex(ValueError, 'grid_xy'):
            BlockPhase((27, 49), (14, 14), (2, 0))
        with self.assertRaisesRegex(ValueError, 'grouped_sampling'):
            BlockPhase((27, 49), (14, 14), (2, 3), grouped='False')
        g = BlockPhase((27, 49), (14, 14), (2, 3))
        for ids in ([-1], [6], [2.5], torch.tensor([6]), torch.tensor([0.5])):
            with self.assertRaisesRegex(ValueError, 'phase ids'):
                g.token_indices(ids, 'cpu')
        with self.assertRaisesRegex(ValueError, 'parts shape'):
            g.restore(torch.zeros(3, 14, 14))
        with self.assertRaisesRegex(ValueError, 'plane shape'):
            g.gather(torch.zeros(27, 50), [0])

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_cuda(self):
        for grouped in (False, True):
            self._check_cuda(BlockPhase((97, 97), (28, 28), (3, 2), grouped=grouped))

    def _check_cuda(self, g):
        plane = torch.randn(g.hw, device='cuda', requires_grad=True)
        ids = torch.arange(g.count, device='cuda')
        result = g.restore(g.gather(plane, ids))
        self.assertTrue(torch.equal(result, plane))
        result.sum().backward()
        self.assertTrue(torch.equal(plane.grad, torch.ones_like(plane)))
        self.assertTrue(torch.equal(g.token_indices(ids, 'cuda').cpu(),
                                    g.token_indices(g.active, 'cpu')))
        self.assertTrue(torch.equal(g.coords(ids, (5, 7), 'cuda').cpu(),
                                    g.coords(g.active, (5, 7), 'cpu')))


if __name__ == '__main__':
    unittest.main()
