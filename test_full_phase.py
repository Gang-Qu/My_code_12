"""Check exact interleaving, full-frame gradients and simulated/real sensor replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile
import torch

from data import read_pair
from evaluate import standalone
from metrics import loss_terms
from model import DepthModel
from prepare_dataset import prepare
from reconstruct_real import inference_model, run_real, sampling_rule
from sampling import REGULAR_RULE, fixed_coords, gather, phase_plan, restore
from settings import SETTINGS, validate_spatial
from train import training_records


class FullPhaseTests(unittest.TestCase):
    def setUp(self):
        prior = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, prior)
        self.c = dict(SETTINGS, spatial_mode='phase', device='cpu', phase_mask_mode='regular',
                      expected_hw=None, center_crop_hw=None, phase_grid_xy=[3, 2],
                      use_coordinate_prior=True, use_refiner=True)

    def test_regular_strides_padding_and_full_layout(self):
        plan = phase_plan((3672, 5496), [8, 8])
        self.assertEqual((plan['parts'], plan['part_hw'], plan['da_padded_hw']),
                         (64, [459, 687], [462, 700]))
        h, w = 41, 79
        y = np.arange(h*w).reshape(h, w)
        coords = fixed_coords(y.shape, 0, (3, 2), regular=True)
        parts = gather(y, coords)
        for k, part in enumerate(parts):
            sample = y[k//3::2, k%3::3]
            np.testing.assert_array_equal(part[:sample.shape[0], :sample.shape[1]], sample)
        np.testing.assert_array_equal(restore(torch.from_numpy(parts), torch.from_numpy(coords), y.shape), y)
        self.assertEqual((coords[..., 0] >= 0).sum(), h*w)
        self.assertTrue((parts[coords[..., 0] < 0] == 0).all())
        for key, bad in [('phase_grid_xy', [3, 0]), ('phase_mask_mode', 'bad'),
                         ('batch_size', 0), ('phase_refine_rows', -1)]:
            with self.assertRaisesRegex(ValueError, key):
                validate_spatial(dict(self.c, **{key: bad}), training=True)

    def test_recomputed_microbatches_and_halo_match_whole_frame_gradients(self):
        torch.manual_seed(64)
        net = DepthModel(self.c, load_pretrained=False).train()
        self.assertTrue(net.checkpoint_activations)
        with torch.no_grad():
            net.refiner[-1].weight.normal_(0., .02)
            net.coord_embed.weight.normal_(0., .01)
        image = torch.rand(39, 77)
        gt = 1 + image
        valid = gt > 1.1

        def step(rows, recompute):
            net.zero_grad(set_to_none=True)
            net.phase_refine_rows = rows
            net.checkpoint_activations = recompute
            out = net.forward_frame(image, 2)
            loss = loss_terms(out[None], gt[None], valid[None], self.c)['loss']
            loss.backward()
            grads = [p.grad.clone() for p in (net.da.pretrained.patch_embed.proj.weight,
                     net.coord_embed.weight, net.da.depth_head.projects[0].weight, net.refiner[-1].weight)]
            self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads))
            return out.detach(), grads

        expected, ref = step(0, False)
        actual, grads = step(7, True)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(grads, ref):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)

    def test_existing_tile_weights_on_registered_simulation_and_raw_dn(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = dict(self.c, inference_checkpoint=str(root/'tile.pt'), output=str(root/'out'),
                     real_black_dn=255, real_dn_per_unit=4096, inference_batch_size=2)
            for key in ('val_y', 'val_depth', 'real_dir'):
                (root/key).mkdir()
                c[key] = str(root/key)
            raw = np.arange(43*77, dtype=np.uint16).reshape(43, 77)
            y = raw.astype(np.float32)/4096
            tifffile.imwrite(root/'val_y/a.tiff', y, metadata={'units': 'linear'})
            tifffile.imwrite(root/'val_depth/a.tiff', 1+y)
            tifffile.imwrite(root/'real_dir/a.tiff', raw+255)
            saved = dict(SETTINGS, device='cpu', center_crop_hw=[35, 47], use_refiner=True)
            net = DepthModel(saved, load_pretrained=False)
            self.assertFalse(net.checkpoint_activations)
            torch.save(dict(model=net.state_dict(), config=saved, rule=sampling_rule(saved)),
                       c['inference_checkpoint'])
            result = standalone(c)
            self.assertEqual(result['valid_pixels'], y.size)
            model, cfg, _ = inference_model(c, root/'weights.json')
            self.assertEqual(sampling_rule(cfg), REGULAR_RULE)
            self.assertEqual(model.mask_mode, 'regular')
            self.assertEqual(model.grid_xy, (3, 2))
            self.assertIsNone(cfg['center_crop_hw'])
            run_real(model, cfg, root/'real', 'cpu')
            with np.load(root/'out/evaluation/0000_a.npz') as f, np.load(root/'real/0000_a.npz') as g:
                geom = json.loads(g['geometry_json'].item())
                self.assertEqual(geom['phase_plan']['pad_bottom_right'], [1, 1])
                self.assertEqual(f['depth_m'].shape, y.shape)
                np.testing.assert_equal(g['depth_m'], f['depth_m'])
                np.testing.assert_equal(g['measurement'], y)
            tifffile.imwrite(root/'val_y/a.tiff', y, metadata=dict(sensor_hw=[50, 100], origin_xy=[2, 3]))
            with self.assertRaisesRegex(ValueError, 'full sensor'):
                read_pair(root/'val_y/a.tiff', root/'val_depth/a.tiff', cfg)
            _, replay, _ = inference_model(dict(c, inference_geometry='checkpoint'), root/'replay.json')
            self.assertEqual(replay['spatial_mode'], 'tiles')
            self.assertEqual(replay['center_crop_hw'], [35, 47])

    def test_regular_cache_cannot_be_mixed_with_random_sampling(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = dict(self.c, training_input='prepared', prepared_dir=str(root/'cache'))
            for key in ('train_y', 'train_depth'):
                (root/key).mkdir()
                c[key] = str(root/key)
                tifffile.imwrite(root/key/'a.tif', np.ones((37, 56), np.float32))
            self.assertEqual(prepare(c)['rule'], REGULAR_RULE)
            self.assertEqual(len(training_records(c)[0]), 1)
            with self.assertRaisesRegex(ValueError, 'Sampling'):
                training_records(dict(c, phase_mask_mode='fixed'))
