import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from outputs import save_result
from settings import SETTINGS


class MaskMediansTest(unittest.TestCase):
    def test_geometric_center_is_independent_of_valid_depth_and_holes(self):
        from mask_medians import region_depths
        mask = np.ones((3, 5), bool)
        valid = mask.copy()
        pred = np.zeros(mask.shape)
        pred[1, 2] = 15
        gt = np.ones(mask.shape)
        row = region_depths(mask, pred, gt, valid, valid, valid)
        self.assertEqual(row['centroid_yx'], [1., 2.])
        self.assertEqual(row['prediction'], dict(mean_m=1., point_depth_m=15.))
        valid[1, 2] = False
        row = region_depths(mask, pred, gt, valid, mask, valid)
        self.assertEqual(row['point_yx'], [1, 2])
        self.assertEqual(row['prediction'], dict(mean_m=0., point_depth_m=None))
        self.assertEqual(row['gt']['point_depth_m'], 1.)
        mask[1, 2] = False
        row = region_depths(mask, pred, gt, valid, valid, valid)
        self.assertEqual(row['point_yx'], [1, 2])
        self.assertIsNone(row['gt']['point_depth_m'])
        self.assertEqual(row['gt']['mean_m'], 1.)

    def test_different_views_with_equal_crop_shapes(self):
        from mask_medians import CONFIG, run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = root / 'test'
            masks = root / 'masks'
            masks.mkdir(parents=True)
            gt_dir = root/'gt'
            gt_dir.mkdir()
            source = np.arange(48, dtype=np.float32).reshape(6, 8)
            grey = source / 48
            gt = 1 + source / 100
            tifffile.imwrite(gt_dir/'007.tif', (gt * 100).round().astype(np.uint16))
            g = dict(source_hw=[6,8], resized_hw=[6,8], crop_origin_yx=[1,2], hw=[4,4])
            c = dict(SETTINGS, expected_hw=[4,4], center_crop_hw=[4,4], depth_scale=.01)
            save_result(result, '0002_007', grey[1:5,2:6], gt[1:5,2:6]+.1, g, c, gt[1:5,2:6])
            tifffile.imwrite(gt_dir/'008.tif', (gt * 100).round().astype(np.uint16))
            save_result(result, '0003_008', grey[1:5,2:6], gt[1:5,2:6]+.1, g, c, gt[1:5,2:6])
            (result/'metrics.json').write_text(json.dumps(dict(evaluation=dict(config=c))))
            Image.fromarray(np.ones((3, 4), np.uint8)).save(masks/'12.png')
            Image.fromarray(np.zeros((6, 8), np.uint8)).save(masks/'2.png')
            Image.fromarray(np.ones((3, 4), np.uint8)).save(masks/'object_A.TIF')
            (masks/'7').mkdir()
            Image.fromarray(np.zeros((6, 8), np.uint8)).save(masks/'7'/'99.png')
            (masks/'notes.txt').write_text('Not an image')
            run(dict(CONFIG, test_input=str(result), mask_root=str(root/'masks'), gt_input=str(gt_dir),
                     output=str(root/'out')))
            out = root/'out'/'0002_007'
            rows = json.loads((out/'centers.json').read_text())['masks']
            self.assertEqual([r['mask_id'] for r in rows], ['2','12','object_A'])
            second = json.loads((root/'out'/'0003_008'/'centers.json').read_text())
            self.assertEqual([r['mask_id'] for r in second['masks']], ['2','12','object_A'])
            self.assertEqual(rows[0]['compared_pixels'], 0)
            self.assertIsNone(rows[0]['point_yx'])
            self.assertIsNone(rows[0]['prediction']['mean_m'])
            row = rows[1]
            self.assertEqual((row['mask_pixels'], row['covered_pixels'], row['compared_pixels']), (16,4,4))
            self.assertAlmostEqual(row['mean_delta_m'], .1, places=5)
            self.assertEqual(row['point_yx'], [2, 2])
            self.assertTrue((out/'gray_prediction_gt.png').is_file())
            self.assertTrue((out/'prediction_gt.png').is_file())

    def test_png_input_integer_tiff_and_png_only_fallback(self):
        from mask_medians import CONFIG, run
        from evaluate_masks import resize_gt
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mask_dir = root/'one_group'
            mask_dir.mkdir()
            mask = np.zeros((10, 14), np.uint8)
            mask[2:8, 2:10] = 255
            Image.fromarray(mask).save(mask_dir/'5.png')
            gt = (np.arange(35).reshape(5, 7) + 1000).astype(np.uint16)
            gt_path = root/'truth.tiff'
            tifffile.imwrite(gt_path, gt)
            raw_gray = np.arange(140, dtype=np.uint8).reshape(10, 14)
            gray_path = root/'input.png'
            Image.fromarray(raw_gray).save(gray_path)
            grid, hw = (9, 13), (7, 11)
            region = np.s_[1:8, 1:12]
            c = dict(SETTINGS, expected_hw=grid, center_crop_hw=hw, depth_scale=.001, depth_min=.5, depth_max=5.,
                     resize_before_inference_crop=True)
            gt_view = resize_gt(gt,grid)[region].astype(np.float32)*.001
            measured = np.flip(gt_view,axis=1).copy()+.3
            measured[3:6, 4:8] = 7.
            selected = resize_gt(mask, grid)[region] > 0
            result = root/'test'
            base = result/'0000_17'
            png = base.with_suffix('.png')
            save_result(result, base.name, np.zeros(hw,np.float32), measured, {}, c, gt_view)
            base.with_suffix('.npz').unlink()
            tiff = result/(base.name+'_depth_m.tiff')
            integer = np.rint(measured*1000).astype(np.uint16)
            tifffile.imwrite(tiff, integer)
            (result/'metrics.json').write_text(json.dumps(dict(evaluation=dict(config=c))))
            options = dict(CONFIG, test_input=str(png), mask_root=str(mask_dir), gt_input=str(gt_path),
                           measurement_input=str(gray_path), pred_tiff_scale=.001, output=str(root/'out'))
            report = root/'out'/base.name/'centers.json'
            run(options)
            exact = json.loads(report.read_text())
            row = exact['masks'][0]
            self.assertFalse(exact['prediction_is_png_estimate'])
            self.assertEqual(exact['geometry']['crop_origin_yx'], [1,1])
            self.assertEqual(row['compared_pixels'], int(selected.sum()))
            self.assertAlmostEqual(row['gt']['mean_m'], np.mean(gt_view[selected]),places=6)
            self.assertAlmostEqual(row['prediction']['mean_m'], np.mean(integer[selected])*.001,places=6)
            for field, array in [('gt',gt_view),('prediction',integer*.001)]:
                y,x = row['point_yx']
                self.assertTrue(selected[y,x])
                self.assertAlmostEqual(row[field]['point_depth_m'],array[y,x],places=6)
                self.assertEqual(row['point_resized_yx'],[y+1,x+1])
            hidden = root/'preview.png'
            png.rename(hidden)
            run(dict(options, test_input=str(tiff)))
            self.assertEqual(json.loads(report.read_text())['masks'], exact['masks'])
            hidden.rename(png)
            tiff.unlink()
            run(options)
            approx = json.loads(report.read_text())
            self.assertTrue(approx['prediction_is_png_estimate'])
            self.assertGreater(approx['masks'][0]['png_endpoint_pixels'], 0)

    def test_both_resize_to_expected_before_off_center_mask_is_cropped(self):
        from mask_medians import CONFIG, run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            masks = root/'masks'
            masks.mkdir()
            mask = np.zeros((3, 5), np.uint8)
            mask[1, 1] = 255
            Image.fromarray(mask).save(masks/'region.png')
            Image.fromarray(mask).save(masks/'region.bmp')

            # The 3x5 mask doubles to 6x10. After the 3x5 crop at (1,2)
            # the foreground is rows 1,2 and columns 0,1.
            grid_gt = (100 + np.arange(60)).reshape(6, 10).astype(np.uint16)
            gt_file = root/'truth.tif'
            tifffile.imwrite(gt_file, grid_gt.repeat(2, axis=0).repeat(2, axis=1))
            target = grid_gt[1:4, 2:7].astype(np.float32) / 100
            c = dict(SETTINGS, expected_hw=[6,10], center_crop_hw=[3,5], depth_scale=.01)
            geometry = dict(source_hw=[12,20], resized_hw=[6,10], crop_origin_yx=[1,2], hw=[3,5])
            save_result(root, '0000_42', target/2, target, geometry, c, target)
            (root/'metrics.json').write_text(json.dumps(dict(evaluation=dict(config=c))))
            run(dict(CONFIG, test_input=str(root/'0000_42.npz'), mask_root=str(masks),
                     gt_input=str(gt_file), output=str(root/'out')))
            report = json.loads((root/'out'/'0000_42'/'centers.json').read_text())
            self.assertEqual(report['geometry']['crop_origin_yx'], [1,2])
            self.assertEqual([r['mask_id'] for r in report['masks']], ['region.bmp','region.png'])
            for row in report['masks']:
                self.assertEqual(row['mask_pixels'], 4)
                self.assertEqual(row['compared_pixels'], 4)
                # GT values 1.22, 1.23, 1.32, 1.33 directly from the 12x20 source.
                self.assertAlmostEqual(row['gt']['mean_m'], 1.275)
                self.assertEqual(row['point_yx'], [2,1])
                self.assertAlmostEqual(row['mean_delta_m'], 0, places=6)
