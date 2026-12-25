"""Run from encoding_probe with python -m unittest test_seam_stats."""
import json
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import seam_stats as ss
else:
    import seam_stats as ss


def plan(x, y=(0,)):
    return dict(starts_y=y, starts_x=x, tile_hw=[20, 20])


class SeamStatsTest(unittest.TestCase):
    def setUp(self):
        self.p = plan([0, 16, 32, 48])
        self.q = plan([0, 8, 24, 40, 48])
        self.valid = np.ones((20, 68), bool)
        self.x = np.broadcast_to(np.arange(68), self.valid.shape)

    def test_plane_truth_and_no_truth(self):
        d = np.full((8, 12), 2., np.float32)
        d[2:6, 3:9] = 4
        valid = np.ones_like(d, bool)
        d[0, 0] = np.nan
        valid[-1] = False
        r = ss.plane_stats(d, valid, 3.)
        self.assertEqual(r["valid_pixels"], 83)
        self.assertEqual(r["nonfinite_pixels"], 1)
        self.assertAlmostEqual(r["mean_m"], np.nanmean(d[:-1].astype(float)))
        self.assertAlmostEqual(r["std_m"], np.nanstd(d[:-1].astype(float)))
        self.assertAlmostEqual(r["bias_m"], r["mean_m"]-3)
        self.assertEqual(r["outer_minus_center_m"], -2.)
        self.assertAlmostEqual(r["mae_m"], 1.)
        self.assertAlmostEqual(r["rmse_m"], 1.)
        unknown = ss.plane_stats(d, valid)
        for key in ("mae_m", "bias_m", "rmse_m"):
            self.assertIsNone(unknown[key])
        json.dumps(unknown, allow_nan=False)

    def test_signed_shift_and_exact_quantile(self):
        a = self.x.astype(np.float32)
        b = a*.7 + 4
        b[0, 6] = np.inf
        self.valid[4:9, 10] = False
        ref = (b.astype(float)-a)[self.valid & np.isfinite(b)]
        with patch.object(ss, "_CHUNK", 27):
            r = ss.shift_stats(a, b, self.valid, self.p, self.q, 1)
        self.assertEqual(r["nonfinite_pixels"], 1)
        self.assertEqual(r["valid_pixels"], ref.size)
        self.assertAlmostEqual(r["shift_bias_m"], ref.mean(), places=6)
        self.assertAlmostEqual(r["shift_mae_m"], abs(ref).mean(), places=6)
        self.assertAlmostEqual(r["shift_centered_mae_m"], abs(ref-ref.mean()).mean(), places=6)
        self.assertAlmostEqual(r["shift_p95_m"], np.percentile(abs(ref), 95), places=6)

    def test_moving_seams_and_common_step(self):
        # Two-pixel half-width. 13.5 and 17.5 are too close to sample independently.
        self.assertEqual(ss.seam_lines(self.p), ([], [17.5, 33.5, 49.5]))
        self.assertEqual(ss.seam_lines(self.q), ([], [13.5, 25.5, 41.5, 53.5]))
        a, b = (self.x >= 34).astype(float), (self.x >= 26).astype(float)
        r = ss.shift_stats(a, b, self.valid, self.p, self.q, 2)
        self.assertEqual(r["base_seam_profiles"], 20)
        self.assertEqual(r["moved_seam_profiles"], 40)
        self.assertEqual(r["base_seam_step_excess_m"], 1.)
        self.assertEqual(r["moved_seam_step_excess_m"], .5)
        self.assertEqual(r["seam_step_excess_m"], .75)
        self.assertAlmostEqual(r["seam_grad_excess_m"], .25)
        # The scene contains a fixed step, plus a common prediction drift. No seam motion.
        same = ss.shift_stats(a, a+3, self.valid, self.p, self.q, 2)
        self.assertEqual(same["seam_step_excess_m"], 0.)
        self.assertEqual(same["seam_grad_excess_m"], 0.)
        self.assertEqual(same["shift_centered_mae_m"], 0.)
        self.assertEqual(same["shift_bias_m"], 3.)
        reversed_effect = ss.shift_stats(b, a, self.valid, self.p, self.q, 2)
        self.assertEqual(reversed_effect["seam_step_excess_m"], -.75)

    def test_missing_profiles_and_crossings(self):
        # Same x-grid, shifted y-grid. Common perpendicular crossings at x=17.5.
        p = plan([0, 16], self.p["starts_x"])
        q = plan([0, 16], self.q["starts_x"])
        a = np.zeros((68, 36))
        b = a.copy()
        b[34:, 16:20] = 8
        valid = np.ones_like(a, bool)
        valid[33, 0] = False
        r = ss.shift_stats(a, b, valid, p, q, 2)
        self.assertEqual(r["base_seam_profiles"], 31)
        self.assertEqual(r["moved_seam_profiles"], 64)
        self.assertEqual(r["seam_step_excess_m"], 0)
        self.assertGreater(r["shift_mae_m"], 0)
        valid[33] = False
        partial = ss.shift_stats(a, b, valid, p, q, 2)
        self.assertIsNone(partial["base_seam_grad_excess_m"])
        self.assertIsNone(partial["seam_grad_excess_m"])
        self.assertEqual(partial["moved_seam_grad_excess_m"], 0)

    def test_same_layout_and_empty(self):
        same = ss.shift_stats(self.x, self.x, self.valid, self.p, self.p, 2)
        self.assertIsNone(same["seam_step_excess_m"])
        self.assertEqual(same["shift_mae_m"], 0)
        x = self.x[:, :20]
        mask = np.zeros(x.shape, bool)
        r = ss.shift_stats(x, x, mask, plan([0]), plan([0]))
        self.assertEqual(r["valid_pixels"], 0)
        self.assertIsNone(r["shift_p95_m"])
        self.assertIsNone(r["seam_grad_excess_m"])
        self.assertIsNone(ss.plane_stats(x, mask, 1.)["mean_m"])
        json.dumps(r, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "tile plan"):
            ss.shift_stats(x, x, mask, self.p, self.q)
        with self.assertRaisesRegex(ValueError, "band_px"):
            ss.shift_stats(self.x, self.x, self.valid, self.p, self.q, 0)


if __name__ == "__main__":
    unittest.main()
