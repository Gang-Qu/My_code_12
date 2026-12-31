"""Run with python -m unittest tiles_global_reference.test_sampling_refs."""
import unittest

import torch

if __package__:
    from .sampling_refs import sample_references
else:
    from sampling_refs import sample_references


class ReferenceSampling(unittest.TestCase):
    def test_contiguous_patches_cover_all_strata_with_sensor_coordinates(self):
        y = torch.arange(31*46, dtype=torch.float32).view(31, 46)
        valid = torch.ones_like(y, dtype=torch.bool)
        for seed in (None, 37):
            patches, coords = sample_references(y, valid, (13, 7), (68, 105), (3, 4), (6, 8), seed=seed)
            self.assertEqual(patches.shape, (12, 2, 6, 8))
            self.assertEqual(coords.shape, (12, 2))
            self.assertTrue(patches[:, 1].all())
            for i, patch in enumerate(patches[:, 0]):
                r, c = divmod(int(patch[0, 0]), 46)
                torch.testing.assert_close(patch, y[r:r+6, c:c+8])
                centre = torch.tensor([13+r+2.5, 7+c+3.5])
                torch.testing.assert_close(coords[i], 2*centre/torch.tensor([67, 104])-1)
                for start, cell, positions, count in zip((r, c), divmod(i, 4), (26, 39), (3, 4)):
                    lo, hi = cell*positions//count, (cell+1)*positions//count
                    self.assertTrue(lo <= start < hi)
                    if seed is None:
                        self.assertEqual(start, (lo+hi-1)//2)

    def test_local_seed_and_replay(self):
        y = torch.arange(50*73, dtype=torch.float32).view(50, 73)
        args = (y, y >= 0, [0, 0], y.shape, [4, 6], [7, 9])
        before = torch.get_rng_state()
        a = sample_references(*args, seed=123)
        b = sample_references(*args, seed=123)
        c = sample_references(*args, seed=124)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for x1, x2, x3 in zip(a, b, c):
            self.assertTrue(torch.equal(x1, x2))
            self.assertFalse(torch.equal(x1, x3))

    def test_tiny_roi_mask_and_invalid_values(self):
        y = torch.tensor([[4., float('nan'), 7.], [-.1, 3., float('inf')]], requires_grad=True)
        valid = torch.tensor([[True, True, False], [True, True, True]])
        patches, coords = sample_references(y, valid, (1, 2), (4, 7), (2, 3), (5, 5))
        expected = torch.zeros(2, 5, 5)
        expected[0, 1:3, 1:4] = torch.tensor([[4., 0., 0.], [-.1, 3., 0.]])
        expected[1, 1:3, 1:4] = torch.tensor([[1., 0., 0.], [1., 1., 0.]])
        torch.testing.assert_close(patches, expected.expand(6, -1, -1, -1))
        torch.testing.assert_close(coords, torch.zeros(6, 2))
        patches.sum().backward()
        torch.testing.assert_close(y.grad, torch.tensor([[6., 0., 0.], [6., 6., 0.]]))

    def test_bad_inputs(self):
        y = torch.ones(7, 9)
        args = (y, y.bool(), (0, 0), y.shape, (2, 2), (5, 5))
        for index, replacement, key in ((1, y, 'valid'), (2, (1, 0), 'sensor_hw'),
                                        (4, (2, 0), 'grid_hw'), (5, (5., 5), 'patch_hw')):
            with self.assertRaisesRegex(ValueError, key):
                sample_references(*args[:index], replacement, *args[index+1:])


if __name__ == '__main__':
    unittest.main()
