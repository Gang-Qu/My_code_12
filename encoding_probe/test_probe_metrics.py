import json
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import probe_metrics as metrics
else:
    import probe_metrics as metrics


class PairedMetricsTest(unittest.TestCase):
    def test_common_depth_drift_is_not_decoding(self):
        z = np.array([[2., 2., 2., 5.]])
        w = 7-z
        mask = np.ones_like(z, dtype=bool)
        drift = metrics.measure(z, z+1., z, w, mask)
        self.assertGreater(drift['beta'], 0)
        self.assertEqual(drift['centered_beta'], 0.)
        exact = metrics.measure(z, w+1., z, w, mask)
        self.assertEqual(exact['centered_beta'], 1.)
        self.assertEqual(metrics.aggregate([drift,exact])['centered_beta'], .5)
        self.assertIsNone(metrics.measure(z, z+1., z, z+1., mask)['centered_beta'])

    def test_exchange_and_unresponsive(self):
        z = np.array([[2., 2., 5., 5.]])
        w = 7-z
        mask = np.ones_like(z, dtype=bool)
        good = metrics.measure(z, w, z, w, mask)
        self.assertEqual(good['direction_accuracy'], 1)
        self.assertEqual(good['beta'], 1)
        self.assertEqual(good['mae_b_to_original_m'], 3)
        self.assertEqual(good['mae_b_to_code_m'], 0)
        self.assertEqual(good['delta_mae_m'], 0)
        constant = metrics.measure(z, z, z, w, mask)
        self.assertEqual(constant['beta'], 0)
        self.assertEqual(constant['unchanged_fraction'], 1)
        self.assertEqual(constant['direction_accuracy'], 0)
        self.assertEqual(constant['delta_mae_m'], 3)
        opposite = metrics.measure(w, z, z, w, mask)
        self.assertEqual(opposite['opposite_fraction'], 1)
        self.assertEqual(opposite['beta'], -1)

    def test_pooled_beta_uses_energy(self):
        # Two one-metre changes fully followed, one three-metre change ignored.
        a = metrics.measure([[2, 2]], [[3, 3]], [[2, 2]], [[3, 3]], [[1, 1]])
        b = metrics.measure([[5]], [[5]], [[5]], [[2]], [[1]])
        pooled = metrics.aggregate(iter([a, b]))
        self.assertAlmostEqual(pooled['beta'], 2/11)
        self.assertAlmostEqual(pooled['mean_abs_shift_m'], 2/3)
        self.assertAlmostEqual(pooled['mae_b_to_code_m'], 1.)
        self.assertAlmostEqual(pooled['direction_accuracy'], 2/3)
        self.assertEqual(pooled['changed_pixels'], 3)
        json.dumps(pooled, allow_nan=False)

    def test_mask_clear_and_empty(self):
        p = np.array([[1., 2., np.inf, np.nan]])
        q = np.array([[2., 4., 7., 9.]])
        z = np.ones_like(p)
        valid = [[1, 1, 1, 0]]
        result = metrics.measure(p, q, z, None, valid)
        self.assertEqual(result['nonfinite_pixels'], 1)
        self.assertEqual(result['valid_pixels'], 2)
        self.assertEqual(result['changed_pixels'], 0)
        self.assertEqual(result['mae_a_m'], .5)
        self.assertEqual(result['mae_b_to_original_m'], 2.)
        self.assertEqual(result['mean_abs_shift_m'], 1.5)
        self.assertIsNone(result['mae_b_to_code_m'])
        empty = metrics.measure(p, q, z, z, np.zeros_like(z, bool))
        no_change = metrics.measure(p, q, z, z, valid, min_change_m=0)
        for row in (empty, no_change, result, metrics.aggregate([])):
            self.assertIsNone(row['beta'])
            self.assertIsNone(row['direction_accuracy'])
            self.assertIsNone(row['delta_mae_m'])
            json.dumps(row, allow_nan=False)
        with self.assertRaises(ValueError):
            metrics.aggregate([result, no_change])

    def test_thresholds_symmetric(self):
        a = np.full((1, 4), 3, dtype=np.float32)
        b = np.array([[3.1, 2.9, 3.11, 3.09]], dtype=np.float32)
        q = np.array([[3.01, 2.98, 2.98, 3.2]], dtype=np.float32)
        mask = np.ones_like(a, bool)
        for r in (metrics.measure(a, q, a, b, mask), metrics.measure(q, a, b, a, mask)):
            self.assertEqual(r['valid_pixels'], 4)
            self.assertEqual(r['changed_pixels'], 3)
            for key in ('direction_accuracy', 'unchanged_fraction', 'opposite_fraction'):
                self.assertAlmostEqual(r[key], 1/3)

    def test_strips_and_input_checks(self):
        rng = np.random.default_rng(43)
        a, b, z, w = rng.uniform(.6, 9., (4, 31, 19)).astype('f4')
        valid = rng.random(z.shape) > .2
        with patch.object(metrics, '_STRIP_PIXELS', 50):
            r = metrics.measure(a, b, z, w, valid)
        d, shift = w.astype(float)-z, b.astype(float)-a
        sel = valid & (abs(d) >= .1)
        self.assertAlmostEqual(r['beta'], (shift[sel]*d[sel]).sum()/(d[sel]**2).sum())
        self.assertAlmostEqual(r['delta_mae_m'], abs(shift[sel]-d[sel]).mean())
        self.assertAlmostEqual(r['mae_b_to_original_m'], abs(b[valid].astype(float)-z[valid]).mean())
        with self.assertRaisesRegex(ValueError, 'code_b'):
            metrics.measure(a, b, z, w[:-1], valid)
        with self.assertRaisesRegex(ValueError, 'tie_m'):
            metrics.measure(a, b, z, w, valid, tie_m=-.1)


if __name__ == '__main__':
    unittest.main()
