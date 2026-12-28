"""Paired metric and seam checks, including unknown truth, bad pixels and final windows."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if __package__:
    from .reports import Reporter
else:
    from reports import Reporter
from tile_inference import tile_plan

C = dict(depth_min=.6, depth_max=9., depth_l1_weight=1., depth_edge_weight=.1,
         seam_band_px=2, seam_flat_m=.02, tile_hw=[12,16], overlap_hw=[4,6])


def sample(h=10, w=26):
    gt = np.ones((h,w), dtype=np.float32)
    mask = np.ones_like(gt, bool)
    return dict(name='x', y=gt.copy(), measurement_valid=mask, gt=gt, valid=mask.copy()), {
        k:gt.copy() for k in 'ABCDE'}, tile_plan(gt.shape,C)


class ReportsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def test_seam_vs_real_edge(self):
        r = Reporter(self.path, C, 'sim')
        f,p,plan = sample()
        p['A'][:,13:] = 1.5
        res = r.add(f,p,plan)
        self.assertAlmostEqual(res['A']['seam_jump_m'], .1)
        self.assertEqual(res['A']['nearby_jump_m'], 0.)
        self.assertEqual(res['C']['seam_excess_m'], 0.)
        f['gt'][:,13:] = 1.5
        second = r.add(f,p,plan)
        self.assertEqual(second['A']['seam_jump_m'], 0.)
        self.assertAlmostEqual(second['A']['detail']['jump_abs_gradient_ratio'], 1.)
        self.assertEqual(second['A']['mae_m'], 0.)
        self.assertEqual(second['B']['detail']['jump_abs_gradient_ratio'], 0.)
        self.assertEqual(second['B']['accuracy_3pct'], .5)
        r.finish()
        for key in ('summary.json','summary.csv','per_frame.json','per_frame.csv',
                    'depth_bins.csv','depth_bins.png'):
            self.assertTrue((self.path/key).is_file())
        with (self.path/'depth_bins.csv').open(encoding='utf-8-sig') as fp:
            self.assertEqual(len(list(csv.DictReader(fp))), 5*84)

    def test_unlabeled_and_vertical(self):
        r = Reporter(self.path, C, 'real')
        f,p,plan = sample(20,15)
        f['gt'] = f['valid'] = None
        p['B'][10:] += 2.
        s = r.add(f,p,plan)
        self.assertEqual(s['A']['seam_excess_m'], 0.)
        self.assertAlmostEqual(s['B']['seam_excess_m'], .4)
        result = r.finish()
        self.assertNotIn('mae_m', result['A'])
        self.assertFalse((self.path/'depth_bins.csv').exists())

    def test_common_mask_and_pooling(self):
        r = Reporter(self.path, dict(C, plots=False), 'sim')
        f,p,plan = sample(3,4)
        f['gt'][0,0] = 0.
        f['gt'][0,1] = np.nan
        f['gt'][0,2] = 10.
        f['measurement_valid'][0,3] = False
        s = r.add(f,p,plan)
        self.assertEqual(s['B']['valid_pixels'], 8)
        self.assertIsNone(s['B']['seam_excess_m'])
        f['valid'][1,:] = False
        p['A'] += 1.
        r.add(f,p,plan)
        f['valid'].fill(False)
        empty = r.add(f,p,plan)
        self.assertIsNone(empty['B']['mae_m'])
        res = r.finish()
        self.assertAlmostEqual(res['A']['mae_m'], 4./12)
        self.assertEqual(res['B']['valid_pixels'], 12)
        self.assertEqual(sum(b['valid_pixels'] for b in res['A']['depth_bins']), 12)
        self.assertEqual(json.loads((self.path/'summary.json').read_text()), res)


if __name__ == '__main__':
    unittest.main()
