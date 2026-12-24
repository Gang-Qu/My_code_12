"""CPU checks for overlap-based relative depth correction."""
import json
import unittest

import numpy as np
import torch

from tile_bias import TileBias, _bound, _fit, validate_tile_bias
from tile_inference import tile_plan, tiled_predict


class TileBiasTest(unittest.TestCase):
    def test_recover_subpixel_depth_with_one_pass_and_moving_tails(self):
        origin, sensor = (13, 7), (90, 120)
        frame = 2 + torch.arange(19*31).view(19, 31)/1024
        for overlap in ([2, 3], [5, 7]):
            c = dict(tile_hw=[7, 9], overlap_hw=overlap, inference_batch_size=3,
                     tile_bias_strength=1., tile_bias_limit_m=2.)
            plan = tile_plan(frame.shape, c)
            starts = [(y+13, x+7) for y in plan['starts_y'] for x in plan['starts_x']]
            seen = []

            class Scene:
                def forward_tiles(self, parts, origins, sensor_hw):
                    seen.extend(origins)
                    return parts + parts.new_tensor([(y-x)/32 for y, x in origins])[:, None, None]

            actual = tiled_predict(Scene(), frame, c, origin, sensor)
            self.assertEqual(seen, starts)
            # A common shift is unobservable and must survive the fit.
            expected = frame + np.mean([(y-x)/32 for y, x in starts])
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_independent_horizontal_and_vertical_components(self):
        class Scene:
            def forward_tiles(self, parts, origins, sensor_hw):
                return torch.tensor([2 + y + x/2 for y, x in origins])[:, None, None].expand_as(parts)

        for overlap, expected in [([0, 2], torch.tensor([3., 7.])[:, None]),
                                  ([2, 0], torch.tensor([4., 6.])[None, :])]:
            frame = torch.ones(8, 8)
            diag = {}
            c = dict(tile_hw=[4, 4], overlap_hw=overlap, inference_batch_size=1,
                     tile_bias_strength=1., tile_bias_limit_m=3.)
            actual = tiled_predict(Scene(), frame, c, (0, 0), frame.shape, diagnostics=diag)
            self.assertEqual(diag['tile_consistency']['bias_fit']['components'], 2)
            torch.testing.assert_close(actual, expected.expand(2, 2).repeat_interleave(4, 0).repeat_interleave(4, 1))

    def test_median_resists_outlier_after_global_and_diagnostics_keep_old_meaning(self):
        class Scene:
            def forward_global(self, overview, hw, origin, sensor):
                return torch.full_like(overview, 3.)

            def forward_tiles(self, parts, origins, sensor_hw):
                return parts + parts.new_tensor([2. if x == 0 else 4. for y, x in origins])[:, None, None]

        c = dict(tile_hw=[4, 7], overlap_hw=[0, 3], inference_batch_size=2, tile_bias_strength=1.,
                 use_global_depth=True, global_blend=.5, global_max_side=14, global_grid_hw=[1, 1])
        frame = torch.zeros(4, 11)
        diag = {}
        actual = tiled_predict(Scene(), frame, c, (0, 0), frame.shape, diagnostics=diag)
        torch.testing.assert_close(actual, torch.full_like(frame, 3.))
        r = diag['tile_consistency']
        self.assertEqual(r['all']['local']['overlap_mae_m'], 2.)
        self.assertEqual(r['all']['corrected']['overlap_mae_m'], 1.)
        self.assertEqual(r['bias_fit']['mean_abs_median_before_m'], 1.)
        self.assertAlmostEqual(r['bias_fit']['mean_abs_median_after_m'], 0.)
        json.dumps(diag, allow_nan=False)

        class Outlier(Scene):
            def forward_tiles(self, parts, origins, sensor_hw):
                result = super().forward_tiles(parts, origins, sensor_hw)
                result[0, 0, -1] += 80.
                return result

        result = tiled_predict(Outlier(), frame, dict(c, use_global_depth=False, tile_bias_strength=.5),
                               (0, 0), frame.shape, diagnostics=diag)
        self.assertEqual(result[1, 0].item(), 2.25)
        self.assertEqual(result[1, -1].item(), 3.75)
        fit = diag['tile_consistency']['bias_fit']
        self.assertEqual(fit['limited_components'], 1)
        self.assertEqual(fit['mean_abs_median_before_m'], 2.)
        self.assertEqual(fit['mean_abs_median_after_m'], 1.5)

    def test_two_sided_median_and_reused_input_storage(self):
        c = dict(tile_hw=[2, 3], overlap_hw=[0, 1], tile_bias_strength=1., tile_bias_limit_m=3.)
        bias = TileBias(tile_plan((2, 5), c), c)
        scratch = torch.full((2, 3), 3., dtype=torch.float16)
        bias.update(0, 0, scratch)
        scratch[:, 0] = torch.tensor([4., 6.])
        bias.update(0, 1, scratch)
        report = bias.apply(torch.zeros(2, 5), [torch.ones(2)], [torch.ones(3)]*2)
        self.assertEqual(report['mean_abs_median_before_m'], 2.)
        self.assertEqual(report['max_abs_offset_m'], 1.)

    def test_weighted_graph_matches_dense_lstsq_and_nonnegative_guard(self):
        i, j, area = np.array([[0, 0, 1, 2, 4], [1, 2, 3, 3, 5], [16, 8, 5, 7, 10]])
        d = np.array([5., 2., 1., 3., 4.])
        op = (np.eye(7)[i] - np.eye(7)[j]) * np.sqrt(area)[:, None]
        reference = np.linalg.lstsq(op, d*np.sqrt(area), rcond=None)[0]
        np.testing.assert_allclose(_fit(7, i, j, area, d), reference, atol=1e-10)
        bounded, count = _bound(np.array([-2., -1., 3., .2, -.2]),
                                np.array([0, 0, 0, 1, 1]), np.array([0., .3, 3., 1., 1.]), 2.)
        np.testing.assert_allclose(bounded, [0., -.3, .3, .2, -.2], atol=1e-12)
        self.assertEqual(count, 1)

    def test_no_effect_with_single_tile_no_overlap_or_disabled(self):
        class Scene:
            def forward_tiles(self, parts, origins, sensor_hw):
                return parts

        for shape in ((2, 4), (9, 15)):
            frame = torch.rand(shape)
            diag = {}
            c = dict(tile_hw=[3, 5], overlap_hw=[0, 0], inference_batch_size=3)
            for strength in (0., 1.):
                actual = tiled_predict(Scene(), frame, dict(c, tile_bias_strength=strength),
                                       (0, 0), shape, diagnostics=diag)
                self.assertTrue(torch.equal(actual, frame))
                self.assertEqual('bias_fit' in diag['tile_consistency'], bool(strength))
                if strength:
                    self.assertEqual(diag['tile_consistency']['bias_fit']['pairs'], 0)
        for key, value in [('tile_bias_strength', True), ('tile_bias_strength', -1),
                           ('tile_bias_strength', 1.5), ('tile_bias_limit_m', 0.),
                           ('tile_bias_limit_m', float('nan'))]:
            with self.assertRaisesRegex(ValueError, key):
                validate_tile_bias({key: value})


if __name__ == '__main__':
    unittest.main()
