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
        g = BlockPhase((65, 101), (28, 42), (2, 2))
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
        g = BlockPhase((97, 97), (28, 28), (3, 2))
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
