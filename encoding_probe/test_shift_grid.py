"""No datasets or external weights. Validate overlap, registration and checkpoint replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

if __package__:
    from .shift_grid import _render, load_tiles, shifted_plan
else:
    from shift_grid import _render, load_tiles, shifted_plan

from model import DepthModel
from reconstruct_real import sampling_rule
from settings import SETTINGS
from tile_inference import tile_plan, tiled_predict


class ShiftGridTest(unittest.TestCase):
    def test_native_grid_and_patch_phase(self):
        hw = (3672, 5496)
        c = dict(depth_backend='da', tile_hw=[588, 812], overlap_hw=[140, 140])
        original = tile_plan(hw, c)
        base = shifted_plan(hw, c, [0, 0])
        for k, v in original.items():
            self.assertEqual(v, base[k])
        self.assertEqual(base['grid_hw'], [8, 8])
        half = shifted_plan(hw, c, 'half')
        self.assertEqual(half['shift_yx'], [224, 336])
        self.assertEqual(half['grid_hw'], [9, 9])
        self.assertEqual(half['starts_y'][1:-1], list(range(224, 3084, 448)))
        self.assertEqual(half['starts_x'][1:-1], list(range(336, 4684, 672)))
        self.assertTrue(half['shift_preserves_pitch'])
        with self.assertWarnsRegex(UserWarning, '32-pixel'):
            dpt = shifted_plan(hw, dict(c, depth_backend='psf_dpt'), 'half')
        self.assertFalse(dpt['shift_preserves_pitch'])
        for shift in ((0, 336), (224, 0), 'half'):
            p = shifted_plan(hw, c, shift)
            self.assertEqual(p['changed_yx'], list(map(bool, p['shift_yx'])))
            for i, key in enumerate(('starts_y', 'starts_x')):
                starts = p[key]
                self.assertEqual(starts[0], 0)
                self.assertEqual(starts[-1]+p['tile_hw'][i], hw[i])
                self.assertTrue(all(0 < b-a <= p['stride_hw'][i] for a,b in zip(starts, starts[1:])))
            self.assertEqual(json.loads(json.dumps(p)), p)

    def test_no_op_rejected_and_partial_movement_recorded(self):
        c = dict(tile_hw=[588, 812], overlap_hw=[140, 140])
        p = shifted_plan((128, 5000), c, [224, 336])
        self.assertEqual(p['changed_yx'], [False, True])
        with self.assertRaisesRegex(ValueError, 'No interior'):
            shifted_plan((128, 5000), c, [224, 0])
        with self.assertRaisesRegex(ValueError, 'No interior'):
            shifted_plan((128, 140), c, 'half')
        for shift in ([-1,0], [0,672], [True,0], [448,0], [1.2, 3], ['1',0], [np.nan, 0]):
            with self.assertRaisesRegex(ValueError, 'shift_yx'):
                shifted_plan((3672, 5496), c, shift)

    def test_pixels_and_global_coordinates_unchanged(self):
        y = torch.arange(63)[:,None]+3
        x = torch.arange(86)[None,:]+12
        frame = (1000*y+x).float()
        sensor, origin = (70,110), (3,12)
        class Echo:
            def forward_tiles(net, parts, origins, sensor_hw):
                self.assertEqual(sensor_hw, sensor)
                for p, (row,col) in zip(parts, origins):
                    self.assertEqual(p[0,0].item(), row*1000+col)
                    self.assertEqual(p[-1,-1].item(), (row+27)*1000+col+34)
                return parts
        c = dict(tile_hw=[28,35], overlap_hw=[7,7], inference_batch_size=3)
        for shift in ((0,14), (14,0), (14,14)):
            plan = shifted_plan(frame.shape, c, shift)
            out, diag = _render(Echo(), frame, c, origin, sensor, plan)
            torch.testing.assert_close(out, frame, atol=1e-5, rtol=1e-6)
            self.assertEqual(diag['tile_consistency']['all']['local']['overlap_mae_m'], 0.)
            self.assertEqual(list(np.shape(diag['tile_means_m']['local'])), plan['grid_hw'])

    def test_checkpoint_replay_with_and_without_correction(self):
        c = dict(SETTINGS, device='cpu', depth_backend='psf_lite', psf_lite_width=4,
                 use_coordinate_prior=True, use_refiner=False, spatial_mode='tiles',
                 tile_hw=[35,42], overlap_hw=[8,9], inference_batch_size=2, global_max_side=28,
                 global_blend=.5, sensor_hw=[100,120], phase_arch='legacy', phase_mask_mode='fixed',
                 freeze_psf_lite=False, freeze_encoder=False, expected_hw=None)
        y = np.random.default_rng(165).random((78, 92), dtype=np.float32)
        origin, sensor = (9,11), (100,120)
        with TemporaryDirectory() as root, torch.random.fork_rng(devices=[]):
            checkpoint, report = Path(root)/'state.pt', Path(root)/'weights.json'
            for enabled in (False, True):
                c.update(use_global_depth=enabled, tile_bias_strength=.5 if enabled else 0.)
                torch.manual_seed(39)
                net = DepthModel(c, load_pretrained=False).eval()
                with torch.no_grad():
                    net.coord_embed.weight.uniform_(-.05, .05)
                torch.save(dict(config=c, rule=sampling_rule(c), model=net.state_dict()), checkpoint)
                stats = {}
                ref = tiled_predict(net, torch.from_numpy(y), c, origin, sensor, diagnostics=stats)
                predict, replay = load_tiles(checkpoint, 'cpu', dict(inference_batch_size=2), report)
                self.assertEqual(replay['use_global_depth'], enabled)
                self.assertEqual(replay['tile_bias_strength'], c['tile_bias_strength'])
                self.assertEqual(json.loads(report.read_text(encoding='utf8'))['loaded_numel'],
                                 sum(p.numel() for p in net.parameters()))
                out, plan, diag = predict(y, origin, sensor, [0, 0])
                np.testing.assert_array_equal(out, ref.numpy())
                self.assertEqual(diag['tile_consistency'], stats['tile_consistency'])
                moved, plan2, diag2 = predict(y, origin, sensor, [16, 16])
                self.assertTrue(np.isfinite(moved).all())
                self.assertFalse(np.array_equal(moved, out))
                self.assertNotEqual(plan['starts_y'], plan2['starts_y'])
                json.dumps(diag2, allow_nan=False)
                np.testing.assert_array_equal(predict(y, origin, sensor)[0], out)
                with self.assertRaisesRegex(ValueError, 'float32'):
                    predict(y.astype('f8'), origin, sensor)
                with self.assertRaisesRegex(ValueError, 'sensor_hw'):
                    predict(y, (30,40), sensor)
                with self.assertRaisesRegex(ValueError, 'sensor_hw'):
                    predict(y, origin, (120,130))
                with self.assertRaisesRegex(ValueError, 'range'):
                    load_tiles(checkpoint, 'cpu', dict(probe_depth_range_m=(.1, 100.)), report)
            c.update(spatial_mode='phase', use_global_depth=False)
            torch.save(dict(config=c, rule=sampling_rule(c), model=net.state_dict()), checkpoint)
            with self.assertRaisesRegex(ValueError, 'spatial_mode=tiles'):
                load_tiles(checkpoint, 'cpu', {}, report)


if __name__ == '__main__':
    unittest.main()
