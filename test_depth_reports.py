import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import tifffile

from metrics import EpochStats
from outputs import PREVIEW_GAP, PREVIEW_TOP, read_test_panels, save_result, write_depth_report


class DepthReportTests(unittest.TestCase):
    def test_stream_metrics_preserve_vertical_jumps_and_ignore_invalid_boundaries(self):
        config = dict(depth_min=.5, depth_max=5., depth_l1_weight=1., depth_edge_weight=.1)
        gt = np.array([[[1., 1., 1.], [1., 1., np.nan], [3., 3., 3.], [3., 3., 3.]]])
        pred = np.full_like(gt, 2.)
        valid = np.isfinite(gt)
        stats = EpochStats(config)
        with patch('metrics.STATS_STRIP_PIXELS', 6):
            row = stats.update(pred, gt, valid)
        result = stats.result()
        self.assertEqual(result['edge_pairs'], 14)
        self.assertEqual(result['valid_pixels'], 11)
        self.assertAlmostEqual(result['bias_m'], -1/11)
        self.assertAlmostEqual(result['depth_edge'], 4/14)
        self.assertEqual(row['detail'], result['detail'])
        self.assertEqual(row['detail']['jump_pairs'], 2)
        self.assertEqual(row['detail']['jump_gradient_mae_m'], 2.)
        self.assertEqual(row['detail']['jump_abs_gradient_ratio'], 0.)
        self.assertEqual(row['detail']['other_gradient_mae_m'], 0.)
        reference = EpochStats(config)
        reference.update(pred, gt, valid)
        self.assertEqual(result, reference.result())

    def test_npz_switch_and_excluded_gt_do_not_change_predictions(self):
        c = dict(depth_min=.5, depth_max=1.)
        y = np.zeros((131, 201), np.float32)
        gt = np.full_like(y, .5)
        gt[0, 0] = gt[130, 200] = 0
        pred = np.full_like(y, .5)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_result(root, 'arrays', y, pred, {}, c, gt, save_npz=False)
            self.assertFalse((root/'arrays.npz').exists())
            np.testing.assert_array_equal(tifffile.imread(root/'arrays_depth_m.tiff'), pred)
            gt_rgb, pred_rgb = read_test_panels(root/'arrays.png')
            self.assertEqual(gt_rgb.shape, (*gt.shape, 3))
            np.testing.assert_array_equal(gt_rgb[0, 0], [128]*3)
            np.testing.assert_array_equal(gt_rgb[-1, -1], [128]*3)
            np.testing.assert_array_equal(gt_rgb[0, 1], [0, 0, 255])
            np.testing.assert_array_equal(pred_rgb[0, 0], [0, 0, 255])
            save_result(root, 'train', y, pred, {}, c, gt, save_arrays=False)
            self.assertEqual(list(root.glob('train*')), [root/'train.png'])
            with Image.open(root/'train.png') as image:
                self.assertEqual(image.size, (3*y.shape[1] + 2*PREVIEW_GAP, y.shape[0] + 40))
                self.assertEqual(image.getpixel((2*y.shape[1]+PREVIEW_GAP, PREVIEW_TOP)), (128,)*3)
            save_result(root, 'default', y, pred, {}, c, gt)
            with np.load(root/'default.npz') as f:
                np.testing.assert_array_equal(f['gt_m'], gt)
                np.testing.assert_array_equal(f['depth_m'], pred)

    def test_pooled_metrics_empty_bins_break_lines(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        stats = EpochStats(dict(depth_min=1., depth_max=1.3, depth_l1_weight=1., depth_edge_weight=.1))
        for pred, gt in (([1., 1.125, 1.25], [1., 1., 1.25]), ([1.25], [1.])):
            stats.update(np.array([[pred]]), np.array([[gt]]), np.ones((1, 1, len(gt)), bool))
        report = dict(stats.result(), epoch=5, evaluation=dict(split='train', bin_width_m=.1))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'epoch005'
            with patch.object(plt, 'close', wraps=plt.close) as close:
                write_depth_report(path, report)
                axes = close.call_args.args[0].axes
            self.assertTrue((path/'depth_bins.png').is_file())
            self.assertEqual(len(axes), 4)
            for ax, expected in zip(axes, ([.125, np.nan, 0], [200/3, np.nan, 100],
                                           [100/3, np.nan, 100], [75, 0, 25])):
                line, = ax.lines
                np.testing.assert_allclose(line.get_xdata(), [1.05, 1.15, 1.25])
                np.testing.assert_allclose(line.get_ydata(), expected)
            parsed = json.loads((path/'metrics.json').read_text(encoding='utf-8'))
            self.assertEqual(parsed, report)
            with (path/'depth_bins.csv').open(encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertEqual(set(rows[0]), set(report['depth_bins'][0]))
            self.assertAlmostEqual(float(rows[0]['mae_m']), .125)
            self.assertEqual(rows[1]['delta1'], '')
            self.assertIsNone(parsed['depth_bins'][1]['accuracy_3pct'])
            with self.assertRaises(ValueError):
                write_depth_report(path, dict(report, loss=float('nan')))


if __name__ == '__main__':
    unittest.main()
