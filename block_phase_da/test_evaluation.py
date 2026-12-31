"""Native-grid metric and export checks. No pretrained weights required."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
import torch

from block_phase_da import evaluation as ev


def _frame(name, gt, y=None):
    y = np.ones_like(gt) if y is None else y
    return dict(name=name, y=y, gt=gt, origin_yx=(2, 5), sensor_hw=(53, 78),
                measurement_valid=y > 0, valid=None if gt is None else gt > 0,
                coverage_percent=100.)


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.c = dict(stage=2, compare_stages=True, block_hw=[14, 14], grid_xy=[2, 2],
                      depth_min=1., depth_max=9., depth_l1_weight=1., depth_edge_weight=.1,
                      test_save_npz=True, real_save_npz=False, plots=False, preview_width=360)

    def check(self, split, frames):
        def predict(net, frame, c, device, stages):
            self.assertFalse(net.training or torch.is_grad_enabled())
            self.assertEqual(stages, [2] if split == 'train' else [1, 2])
            return {s: frame['y'] + s for s in stages}

        with patch.object(ev, 'read_frame', lambda c, split, f: f), patch.object(ev, 'predict_stages', predict):
            return ev.evaluate(torch.nn.Identity(), self.c, 'cpu', frames, split, self.path, True, epoch=4)

    def test_mask_and_pixel_weighting(self):
        frames = [_frame('a', np.array([[3, np.nan, 1, 10]], 'f')),
                  _frame('b', np.array([[2, 4]], 'f'), np.array([[0, 2]], 'f')),
                  _frame('excluded', np.zeros((2, 2), 'f'))]
        result = self.check('sim', frames)
        self.assertEqual(result['skipped_frames'], ['excluded'])
        self.assertEqual(result['valid_pixels'], 3)
        self.assertAlmostEqual(result['mae_m'], 2/3)
        self.assertAlmostEqual(result['accuracy_3pct'], 2/3)
        self.assertEqual(sum(r['valid_pixels'] for r in result['depth_bins']), 3)
        self.assertEqual(len(result['depth_bins']), 80)
        self.assertTrue((self.path/'0000_a_stages.png').is_file())
        with np.load(self.path/'stage1'/'0000_a.npz') as data:
            self.assertEqual(json.loads(str(data['geometry_json']))['sensor_origin_yx'], [2, 5])
            np.testing.assert_array_equal(data['depth_m'], frames[0]['y']+1)
        with (self.path/'stage_comparison.csv').open(encoding='utf-8-sig') as f:
            pooled = [r for r in csv.DictReader(f) if r['source'] == 'pooled']
        self.assertEqual([float(r['mae_m']) for r in pooled], [1., 2/3])

    def test_real_and_train(self):
        y = np.ones((15, 29), 'f')
        y[:, 14:] += 1.
        real = self.check('real', [_frame('r', None, y)])
        self.assertNotIn('mae_m', real)
        self.assertNotIn('seam_gradient_mae_m', real)
        self.assertEqual(real['seam_pairs'], 15*2+29)
        self.assertEqual(real['interior_jump_m'], 0.)
        self.assertAlmostEqual(real['seam_jump_m'], 15/59)
        self.assertFalse(list(self.path.rglob('*.npz')))
        np.testing.assert_array_equal(tifffile.imread(self.path/'0000_r_depth_m.tiff'), y+2)
        train = self.check('train', [_frame('t', y+2, y)])
        self.assertEqual(train['seam_gradient_mae_m'], 0.)
        self.assertEqual(train['seam_flat_pairs'], 59-15)
        self.assertFalse((self.path/'stage1'/'0000_t.png').exists())

    def test_seam_gradient_direction_and_invalid_neighbors(self):
        z = np.array([[1, 1, 3, 3, 2]], 'f')
        with patch.object(ev, 'STATS_STRIP_PIXELS', 1):
            totals = ev._pair_sums(z, z != 2, 5-z, [1, 2], .02)
        result = ev._scores(totals, False)
        self.assertEqual(result['seam_pairs'], 1)
        self.assertEqual(result['seam_gradient_mae_m'], 4.)
        self.assertIsNone(result['seam_flat_jump_m'])
        self.assertEqual(result['interior_flat_pairs'], 2)
