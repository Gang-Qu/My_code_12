import unittest

import numpy as np
import torch

from tile_training import overlap_loss, training_windows, validate_training_windows


class TrainingWindows(unittest.TestCase):
    def setUp(self):
        self.c = dict(tile_hw=[4, 6], overlap_hw=[1, 2], seed=41, batch_size=2,
                      train_batches_per_frame=1, overlap_loss_weight=.05)
        self.mask = np.ones((18, 23), bool)

    def test_reproducible_strata_and_sensor_edges(self):
        c = dict(self.c, tile_boundary_probability=1.)
        def samples():
            return [next(training_windows(self.mask, c, 1, i)) for i in range(9)]
        groups = samples()
        self.assertEqual(groups, samples())
        starts = {batch[0] for batch in groups}
        self.assertTrue({(0, 0), (0, 17), (14, 0), (14, 17)} <= starts)
        self.assertTrue(any(5 <= y < 10 and 6 <= x < 12 for y, x in starts))
        self.assertNotEqual(groups[0], next(training_windows(self.mask, c, 2, 0)))
        for (y, x), (r, s) in groups:
            self.assertIn((abs(y-r), abs(x-s)), ((3, 0), (0, 4)))

    def test_multiple_batches_and_independent_crops(self):
        c = dict(self.c, train_batches_per_frame=2, batch_size=6)
        batches = list(training_windows(self.mask, c, 2, 20))
        self.assertEqual(list(map(len, batches)), [6, 6])
        for batch in batches:
            for (y, x), (r, s) in zip(batch[::2], batch[1::2]):
                self.assertIn((abs(y-r), abs(x-s)), ((3, 0), (0, 4)))
        c.update(batch_size=3, overlap_loss_weight=0., overlap_hw=[0, 0])
        samples = list(training_windows(self.mask, c, 7, 9))
        self.assertEqual(list(map(len, samples)), [3, 3])
        self.assertEqual(len(set(samples[0] + samples[1])), 6)

    def test_sparse_mask_empty_or_small_frame(self):
        mask = np.zeros((300, 301), bool)
        self.assertEqual(list(training_windows(mask, self.c, 1, 0)), [])
        mask[-1, -1] = True
        self.assertEqual(list(training_windows(mask, self.c, 1, 0)), [[(296, 295)]])
        self.assertEqual(list(training_windows(np.ones((2, 3), bool), self.c, 1, 0)), [[(0, 0)]])
        for i in range(10):
            (y, x), (r, s) = next(training_windows(np.ones((3, 7), bool), self.c, 1, i))
            self.assertEqual((y, r), (0, 0))
            self.assertEqual({x, s}, {0, 1})

    def test_invalid_settings(self):
        for name, value in [('batch_size', 1), ('batch_size', 3), ('train_batches_per_frame', 0),
                            ('overlap_loss_weight', float('nan')), ('tile_boundary_probability', 1.5),
                            ('overlap_hw', [0, 0])]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                validate_training_windows(dict(self.c, **{name: value}))


class OverlapLoss(unittest.TestCase):
    def test_absolute_correspondence_masks_pixel_weighting_and_both_gradients(self):
        origins = [(1, 4), (0, 2), (1, 2), (3, 2)]
        ref = torch.arange(60).reshape(6, 10).float()
        pred = torch.stack([ref[y:y+3, x:x+4] for y, x in origins])
        valid = torch.ones_like(pred, dtype=torch.bool)
        self.assertEqual(overlap_loss(pred, valid, origins).item(), 0.)
        pred[0] += 1.
        pred[3] += 2.
        valid[0, 0, 0] = False
        valid[1, 1, 3] = False
        pred[0, 0, 0] = float('nan')
        pred.requires_grad_(True)
        loss = overlap_loss(pred, valid, origins)
        # First pair contributes two usable pixels, second contributes four.
        self.assertAlmostEqual(loss.item(), (2*1 + 4*2) / 6)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(pred.grad[0, 0, 0].item(), 0.)
        self.assertEqual(pred.grad[0, 0, 1].item(), 0.)
        self.assertAlmostEqual(pred.grad[0, 1, 0].item(), 1/6)
        self.assertAlmostEqual(pred.grad[1, 2, 2].item(), -1/6)
        self.assertAlmostEqual(pred.grad[3, 0, 0].item(), 1/6)
        self.assertAlmostEqual(pred.grad[2, 2, 0].item(), -1/6)

    def test_no_overlap_masked_or_singleton_returns_differentiable_zero(self):
        for origins in [[(0, 0)], [(0, 0), (0, 4)], [(0, 1), (0, 2)]]:
            pred = torch.rand(len(origins), 3, 4, requires_grad=True)
            valid = torch.full_like(pred, origins[0] == (0, 0), dtype=torch.bool)
            loss = overlap_loss(pred, valid, origins)
            self.assertEqual(loss.item(), 0.)
            loss.backward()
            self.assertEqual(pred.grad.abs().sum().item(), 0.)

    def test_large_half_precision_overlap_reduces_in_float32(self):
        pred = torch.zeros(2, 588, 812, dtype=torch.float16)
        pred[1] = 3.
        loss = overlap_loss(pred, torch.ones_like(pred, dtype=torch.bool), [(0, 0), (448, 0)])
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(loss.item(), 3.)
