"""No user data or network downloads required."""
import json
import unittest

import numpy as np
import tifffile
import torch

if __package__:
    from . import test_inputs as fixture
    from .run_compare import DEFAULTS, SETTINGS, compare, run
else:
    import test_inputs as fixture
    from run_compare import DEFAULTS, SETTINGS, compare, run
from tile_inference import tiled_predict


class Pattern:
    """A known, deliberately incorrect offset on either side of a horizontal edge."""
    def __init__(self, bias):
        self.bias = bias
        self.tiles = self.global_calls = 0

    def forward_global(self, overview, shape, origin, sensor):
        self.global_calls += 1
        return overview + .18

    def forward_tiles(self, parts, starts, sensor):
        self.tiles += len(parts)
        sign = parts.new_tensor([1 if x == 9 else -1 for y,x in starts])[:,None,None]
        return parts + self.bias * sign * torch.sign(3-parts)


class FiveWays(unittest.TestCase):
    def setUp(self):
        self.c = {**DEFAULTS, **SETTINGS}
        self.c.update(tile_hw=[64,64],overlap_hw=[16,24],inference_batch_size=2,
                      fit_step_px=2,phase_blur_px=1,global_max_side=56,order_span_px=12)
        phase = np.zeros((64,104),np.float32)
        phase[32:] = 1
        self.phase = phase
        self.frame = dict(name='slab', y=2+3*phase, origin_yx=(4,9), sensor_hw=(70,126),
                          measurement_valid=np.ones(phase.shape,bool))

    def infer(self, net, phase):
        return compare(net,self.c,self.frame,phase,'cpu',self.c,verbose=False)

    def test_exact_original_baselines_and_distinct_surfaces(self):
        net = Pattern(.35)
        p,d = self.infer(net,self.phase)
        self.assertEqual((net.tiles,net.global_calls),(2,1))
        for key in 'ABC':
            options = dict(self.c,use_global_depth=key=='B',tile_bias_strength=1. if key=='C' else 0.)
            z = tiled_predict(net,torch.from_numpy(self.frame['y']),options,(4,9),(70,126))
            np.testing.assert_array_equal(z.numpy(),p[key])
        gt = self.frame['y']
        self.assertGreater(np.abs(p['C']-gt).mean(), .25)
        self.assertLess(np.abs(p['D']-gt).mean(), .01)
        self.assertGreater((p['D'][32]-p['D'][31]).mean(),2.97)
        self.assertTrue(d['phase_fit']['E']['reused_D'])
        np.testing.assert_array_equal(p['D'],p['E'])
        q,_ = self.infer(net,self.phase*69.+7.)
        np.testing.assert_allclose(p['E'],q['E'],atol=1e-6)
        self.assertLessEqual(np.abs(p['D']-p['A']).max(),self.c['tile_bias_limit_m']+1e-6)

    def test_reversal_and_no_order_weight(self):
        net = Pattern(0.)
        self.frame['y'] = 3.1 - .2*self.phase
        p,d = self.infer(net,self.phase)
        diag = d['phase_fit']
        self.assertGreater(diag['order_pairs'],0)
        self.assertGreater(diag['D']['mean_reversal_m'], .19)
        self.assertLess(diag['E']['mean_reversal_m'], .05)
        self.assertGreater(float(p['E'][0].mean()), 2.9)
        self.c['order_weight'] = 0.
        p,d = self.infer(net,self.phase)
        np.testing.assert_array_equal(p['D'],p['E'])

    def test_fallbacks(self):
        net = Pattern(.1)
        for phase in (np.ones_like(self.phase),self.phase):
            p,d = self.infer(net,phase)
            self.assertIn('fallback',d['phase_fit'])
            for method in 'DE':
                np.testing.assert_array_equal(p[method],p['C'])
            self.c['tile_hw'] = [64,104]

    def test_irregular_bottom_and_right_windows(self):
        self.c.update(tile_hw=[31,42],overlap_hw=[13,19],fit_step_px=3,
                      tile_bias_limit_m=.05,inference_batch_size=3)
        self.frame['measurement_valid'][7:14,3:15] = False
        p,diag = self.infer(Pattern(.4),self.phase)
        fit = diag['phase_fit']
        self.assertGreater(fit['overlap_samples'],0)
        self.assertLess(fit['D']['sampled_overlap_mae_m'],fit['sampled_raw_overlap_mae_m'])
        invalid = ~self.frame['measurement_valid']
        for key in 'DE':
            np.testing.assert_array_equal(p[key][invalid],p['A'][invalid])
            self.assertLessEqual(np.abs(p[key]-p['A']).max(),.050002)

    def test_both_modes_end_to_end(self):
        sample = fixture.TwoRuns()
        self.addCleanup(sample.doCleanups)
        sample.setUp()
        options = {**sample.cfg, **{k:v for k,v in SETTINGS.items() if k not in sample.cfg}}
        options.update(output=str(sample.root/'results'),mode='both',tile_bias_strength=1.,
                       fit_step_px=2,zoom_hw=[24,32],order_span_px=12,plots=True,
                       save_depth_tiff=True,preview_width=380,phase_blur_px=3)
        out = run(options)
        for split in ['sim','real']:
            group = out/split
            frame = group/'frames'/'scene'
            for name in ('comparison.png','zoom.png','metrics.json','diagnostics.json'):
                self.assertTrue((frame/name).is_file(),name)
            self.assertEqual((frame/'error.png').is_file(),split=='sim')
            self.assertEqual((group/'depth_bins.png').is_file(),split=='sim')
            summary = json.loads((group/'summary.json').read_text())
            self.assertEqual(list(summary),list('ABCDE'))
            for k,result in summary.items():
                self.assertEqual('mae_m' in result,split=='sim')
                z = tifffile.imread(frame/f'{k}_depth_m.tiff')
                self.assertEqual(z.shape,(39,61))
                self.assertEqual(z.dtype,np.float32)
                if split=='sim':
                    self.assertEqual(result['valid_pixels'],39*61-4)
                    other = tifffile.imread(out/'real'/'frames'/'scene'/f'{k}_depth_m.tiff')
                    np.testing.assert_allclose(z,other,atol=2e-5)


if __name__=='__main__':
    unittest.main()
