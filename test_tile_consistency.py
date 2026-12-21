"""No camera, labels, trained weights or GPU required."""
import json
import unittest

import torch

from tile_consistency import TileConsistency
from tile_inference import tile_plan


class TileConsistencyTest(unittest.TestCase):
    def test_moving_tails_and_triple_overlap(self):
        # Nonuniform last step, odd windows, and more than two simultaneous views.
        for overlap in ([2, 3], [5, 7], [0, 0]):
            with self.subTest(overlap=overlap):
                shape = (19, 31)
                plan = tile_plan(shape, dict(tile_hw=[7, 9], overlap_hw=overlap))
                tracker = TileConsistency(plan)
                h, w = plan['tile_hw']
                scene = torch.arange(19*31, dtype=torch.float32).reshape(shape) / 128
                errors = dict(vertical=[], horizontal=[])
                for i, y in enumerate(plan['starts_y']):
                    for j, x in enumerate(plan['starts_x']):
                        patch = scene[y:y+h, x:x+w]
                        # Orthogonal offsets can have opposite signs at successive seams.
                        local = patch + (i % 2) * 2 + (j % 2) * .5
                        tracker.update(i, j, local, patch)
                        if i:
                            area = (plan['starts_y'][i-1] + h - y) * w
                            if area:
                                errors['vertical'].append((area, 2.))
                        if j:
                            area = (plan['starts_x'][j-1] + w - x) * h
                            if area:
                                errors['horizontal'].append((area, .5))
                result = tracker.result()
                json.dumps(result, allow_nan=False)
                errors['all'] = errors['vertical'] + errors['horizontal']
                for name, pairs in errors.items():
                    row = result[name]
                    count = sum(n for n, d in pairs)
                    self.assertEqual(row['pairs'], len(pairs))
                    self.assertEqual(row['pair_pixels'], count)
                    self.assertEqual(row['local']['overlap_mae_m'], sum(n*d for n, d in pairs)/count)
                    self.assertEqual(row['local']['mean_abs_pair_bias_m'], sum(d for n, d in pairs)/len(pairs))
                    self.assertEqual(row['corrected']['overlap_mae_m'], 0.)
                    self.assertEqual(row['corrected']['mean_abs_pair_bias_m'], 0.)

    def test_offsets_cancel_only_within_a_pair(self):
        tracker = TileConsistency(tile_plan((2, 5), dict(tile_hw=[2, 3], overlap_hw=[0, 1])))
        z = torch.full((2, 3), 3., dtype=torch.float16)
        tracker.update(0, 0, z, z)
        # Reusing a buffer must not overwrite an earlier cached strip.
        z[:, :] = torch.tensor([[2.], [4.]])
        tracker.update(0, 1, z, z)
        stats = tracker.result()
        self.assertEqual(stats['all']['local'], stats['all']['corrected'])
        self.assertEqual(stats['horizontal']['local']['overlap_mae_m'], 1.)
        self.assertEqual(stats['horizontal']['local']['mean_abs_pair_bias_m'], 0.)
        self.assertIsNone(stats['vertical']['local']['overlap_mae_m'])

    def test_no_overlap_and_stream_validation(self):
        for hw in [(1, 1), (6, 10)]:
            plan = tile_plan(hw, dict(tile_hw=[3, 5], overlap_hw=[0, 0]))
            tracker = TileConsistency(plan)
            z = torch.ones(plan['tile_hw'])
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                tracker.result()
            with self.assertRaisesRegex(ValueError, 'row-major'):
                tracker.update(0, 1, z, z)
            with self.assertRaisesRegex(ValueError, 'tile_hw'):
                tracker.update(0, 0, z, z[None])
            for i in range(plan['grid_hw'][0]):
                for j in range(plan['grid_hw'][1]):
                    tracker.update(i, j, z, z)
            row = tracker.result()['all']
            self.assertEqual((row['pairs'], row['pair_pixels']), (0, 0))
            self.assertIsNone(row['local']['overlap_mae_m'])
            self.assertIsNone(row['corrected']['mean_abs_pair_bias_m'])


if __name__ == '__main__':
    unittest.main()
