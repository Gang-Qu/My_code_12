"""Run from My_code_12 with python -m unittest tiles_global_reference.test_evaluation."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
import torch

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tile_inference import tile_plan
from tiles_global_reference import evaluation


def _frame(name, values, depth=None, coverage=100.):
    y = np.asarray(values, dtype='f')
    gt = None if depth is None else np.asarray(depth, dtype='f')
    return dict(name=name, origin_yx=(31, 5), sensor_hw=(64, 128), y=y, gt=gt,
                measurement_valid=y > 0, valid=None if gt is None else gt > 0, coverage_percent=coverage)


def _predict(net, frame, c, device, *, enabled, controls):
    assert not net.training and not torch.is_grad_enabled()
    z = frame['y'] + (0. if enabled else 1.)
    extras = None
    if controls:
        extras = ({k: z for k in 'ABCDE'}, np.ones((1, 1), dtype='f'), tile_plan(z.shape, c))
    report = {'all': {'corrected': dict(overlap_mae_m=.2, mean_abs_pair_bias_m=.1)}}
    return z, report, extras


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.c = dict(tile_hw=[8, 8], overlap_hw=[2, 2], depth_min=1., depth_max=9.,
                      depth_l1_weight=1., depth_edge_weight=0., min_train_depth_percent=50.,
                      pipeline='tiles', compare_without_references=True, use_references=True,
                      real_save_npz=False, test_save_npz=True, plots=False)

    def run_eval(self, pairs, split):
        with patch.object(evaluation, 'read_frame', lambda c, s, f: f), patch.object(evaluation, 'predict', _predict):
            return evaluation.evaluate(torch.nn.Identity(), self.c, 'cpu', pairs, split, self.folder, True, epoch=7)

    def test_sim_masked_pairing_and_exports(self):
        frames = [_frame('a', [[2, 3, 0]], [[2, 2, 3]]),
                  _frame('b', [[4, 7, 9]], [[4, np.nan, 10]], 50.),
                  _frame('c', [[2]], [[2]], 49.), _frame('d', [[2]], [[0]])]
        r = self.run_eval(frames, 'sim')
        self.assertEqual(r['skipped_frames'], ['c', 'd'])
        self.assertEqual(r['valid_pixels'], 3)
        self.assertAlmostEqual(r['mae_m'], 1/3)
        self.assertAlmostEqual(r['accuracy_3pct'], 2/3)
        self.assertAlmostEqual(r['bias_m'], 1/3)
        self.assertEqual(len(r['depth_bins']), 80)
        self.assertEqual(sum(b['valid_pixels'] for b in r['depth_bins']), 3)
        with np.load(self.folder/'0000_a.npz') as bundle:
            self.assertEqual(json.loads(str(bundle['geometry_json']))['sensor_origin_yx'], [31, 5])
            np.testing.assert_array_equal(bundle['measurement_valid'], frames[0]['measurement_valid'])
        with (self.folder/'reference_comparison.csv').open(encoding='utf-8-sig') as f:
            self.assertEqual([float(r['mae_improvement_m']) for r in csv.DictReader(f)], [1., 1.])
        self.assertTrue((self.folder/'without_references'/'tile_consistency.json').exists())

    def test_real_without_gt(self):
        frames = [_frame('x', [[0, 4, 5, 6]])]
        result = self.run_eval(frames, 'real')
        self.assertNotIn('mae_m', result)
        self.assertEqual(result['per_image'][0]['p50_m'], 5.)
        self.assertAlmostEqual(result['below_5m_fraction'], 1/3)
        self.assertEqual(result['invalid_fraction'], .25)
        self.assertFalse(list(self.folder.rglob('*.npz')))
        np.testing.assert_array_equal(tifffile.imread(self.folder/'0000_x_depth_m.tiff'), frames[0]['y'])

    def test_sample_limit_counts_valid_frames(self):
        invalid = _frame('invalid', [[2]], [[0]])
        good = _frame('eligible', [[3]], [[3]])
        with patch.object(evaluation,'read_frame',lambda c,s,f:f), patch.object(evaluation,'predict',_predict):
            def sample(items):
                return evaluation.evaluate(torch.nn.Identity(),self.c,'cpu',items,'train',
                                           self.folder,False,max_frames=1)
            self.assertEqual(sample([invalid])['valid_pixels'],0)
            result = sample([invalid,good,good])
            self.assertEqual(result['skipped_frames'],['invalid'])
            self.assertEqual([r['source'] for r in result['per_image']],['eligible'])

    def test_joint_controls_and_metrics_only_train(self):
        self.c.update(pipeline='joint', joint_controls=True, use_references=False, test_save_npz=False)
        frames = [_frame('example', [[2, 3], [4, 6]], [[2, 2], [4, 5]])]
        self.assertEqual(self.run_eval(frames, 'train')['bias_m'], 1.5)
        self.assertFalse(list(self.folder.rglob('*.tiff')))
        self.assertEqual(self.run_eval(frames, 'sim')['mae_m'], 1.5)
        self.assertFalse((self.folder/'without_references').exists())
        folder = self.folder/'joint_controls'
        self.assertTrue((folder/'frames'/'example'/'comparison.png').exists())
        self.assertEqual(set(json.loads((folder/'summary.json').read_text())), set('ABCDE'))


if __name__ == '__main__':
    unittest.main()
