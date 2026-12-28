"""Check exact local Tiles parity and agreement on the shared sampled lattice."""
import json
import unittest

import numpy as np
import torch

if __package__:
    from .reference import raw_tiles
else:
    from reference import raw_tiles
from tile_inference import tile_plan, tiled_predict


class Offset:
    def __init__(self):
        self.starts = []

    def forward_tiles(self, parts, starts, sensor):
        self.starts.extend(starts)
        bias = parts.new_tensor([(y-x)/4 for y,x in starts])
        return parts + bias[:,None,None]


class Reference(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(tile_hw=[17,25], overlap_hw=[11,14], inference_batch_size=4,
                        inference_precision='float32', use_global_depth=True,
                        global_blend=.5, tile_bias_strength=1.)
        self.c = dict(fit_step_px=4, overlap_sigma_m=.25)
        self.frame = dict(y=np.arange(38*57, dtype=np.float32).reshape(38,57)/256,
                          origin_yx=(9,13), sensor_hw=(70,100))

    def infer(self):
        net = Offset()
        actual, conf, plan, d = raw_tiles(net, self.cfg, self.frame, 'cpu', self.c, False)
        other = Offset()
        original = dict(self.cfg, use_global_depth=False, tile_bias_strength=0.)
        expected = tiled_predict(other, torch.from_numpy(self.frame['y']), original,
                                 self.frame['origin_yx'], self.frame['sensor_hw'])
        np.testing.assert_array_equal(expected.numpy(), actual)
        self.assertEqual(conf.dtype, np.float32)
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(net.starts, other.starts)
        self.assertEqual(plan, tile_plan(actual.shape, self.cfg))
        self.assertTrue(self.cfg['use_global_depth'])
        self.assertEqual(self.cfg['tile_bias_strength'], 1.)
        json.dumps(d, allow_nan=False)
        return conf, plan, d

    def test_uneven_last_windows_and_three_way_overlap(self):
        conf, plan, d = self.infer()
        fields = []
        h,w = plan['tile_hw']
        for y in plan['starts_y']:
            for x in plan['starts_x']:
                field = np.full(self.frame['y'].shape, np.nan)
                field[y:y+h, x:x+w] = (y+9-x-13)/4
                fields.append(field[::4,::4])
        std = np.nanstd(fields,axis=0)
        np.testing.assert_allclose(conf, 1/(1+(std/.25)**2), atol=2.e-6)
        self.assertGreater(d['max_windows'], 2)
        self.assertEqual(d['overlap_pixels'], int((np.isfinite(fields).sum(0)>1).sum()))
        self.assertEqual(d['sampled_pixels'], std.size)
        self.assertAlmostEqual(d['overlap_std_max_m'], std.max(), places=5)

    def test_no_overlap_even_for_tiles_without_samples(self):
        self.cfg.update(tile_hw=[19,19], overlap_hw=[0,0])
        self.c.update(fit_step_px=23)
        conf, _, d = self.infer()
        np.testing.assert_array_equal(conf, np.ones((2,3)))
        self.assertEqual(d['overlap_pixels'],0)
        self.assertIsNone(d['overlap_std_mean_m'])

    def test_single_small_frame(self):
        self.frame['y'] = self.frame['y'][:6,:8]
        conf, _, d = self.infer()
        np.testing.assert_array_equal(conf, np.ones((2,2)))
        self.assertEqual(d['max_windows'],1)

    def test_low_precision_tile_predictions_are_accumulated_in_float32(self):
        class HalfOffset(Offset):
            def forward_tiles(self, parts, starts, sensor):
                return super().forward_tiles(parts, starts, sensor).half()

        cfg = dict(self.cfg, use_global_depth=False, tile_bias_strength=0.)
        expected = tiled_predict(HalfOffset(),torch.from_numpy(self.frame['y']),cfg,
                                 self.frame['origin_yx'],self.frame['sensor_hw'])
        actual, conf, _, _ = raw_tiles(HalfOffset(),self.cfg,self.frame,'cpu',self.c,False)
        np.testing.assert_array_equal(expected.numpy(),actual)
        self.assertEqual(actual.dtype,np.float32)
        self.assertEqual(conf.dtype,np.float32)
        self.assertTrue(np.isfinite(conf).all())

    def test_bad_settings(self):
        for key, value in [('fit_step_px',0), ('overlap_sigma_m',0.), ('overlap_sigma_m',np.nan)]:
            with self.assertRaisesRegex(ValueError, key):
                raw_tiles(Offset(), self.cfg, self.frame, 'cpu', dict(self.c, **{key:value}), False)
        self.frame['origin_yx'] = (60,70)
        with self.assertRaisesRegex(ValueError,'exceed sensor_hw'):
            self.infer()


if __name__ == '__main__':
    unittest.main()
