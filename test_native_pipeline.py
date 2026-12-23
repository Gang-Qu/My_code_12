"""End-to-end native-window training, detector coordinates and checkpoint replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import tifffile
import torch

from evaluate import standalone
from model import DepthModel, load_training_weights
from outputs import PREVIEW_GAP, PREVIEW_TOP
from reconstruct_real import inference_model, reconstruct, resolve_inference_geometry
from settings import SETTINGS, validate_spatial
from train import check_split_overlap, train


class NativePipeline(unittest.TestCase):
    def setUp(self):
        self.c = dict(SETTINGS, device='cpu', spatial_mode='tiles', expected_hw=None,
                      center_crop_hw=None, use_coordinate_prior=True, use_refiner=True,
                      freeze_da=True, checkpoint_da_activations=True, tile_hw=[42, 56],
                      overlap_hw=[14, 14], inference_batch_size=2, epochs=1, batch_size=2,
                      train_batches_per_frame=2, profile_train_steps=2, train_prefetch=True,
                      real_each_epoch=True, seed=41)
        old = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, old)

    def test_train_validate_real_and_replay(self):
        self._run_tiles(False)

    def test_global_train_validate_real_and_replay(self):
        self._run_tiles(True)

    def _run_tiles(self, use_global):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = dict(self.c, output=str(root/'out'), da_weights=str(root/'init.pth'),
                     train_eval_every=1, lr_scheduler='plateau',
                     use_global_depth=use_global, global_max_side=50, report_tile_consistency=True)
            rng = np.random.default_rng(133)
            for key in ('train', 'val'):
                for suffix in ('_y', '_depth'):
                    p = root / (key + suffix)
                    p.mkdir()
                    c[key+suffix] = str(p)
                a = rng.random((81, 104), dtype=np.float32)
                z = 1 + a
                z[0, 0] = np.nan
                tifffile.imwrite(root/(key+'_y')/'a.tiff', a,
                                 metadata=dict(units='linear', origin_xy=[29, 16], sensor_hw=[150, 200]))
                tifffile.imwrite(root/(key+'_depth')/'a.tiff', z)
            c['real_dir'] = c['val_y']
            torch.save(DepthModel(c, load_pretrained=False).da.state_dict(), c['da_weights'])
            run = train(c)
            training = run/'train/epoch001'
            info = json.loads((training/'previews.jsonl').read_text())
            self.assertEqual(info['hw'], [81, 104])
            self.assertEqual(info['pixel_counts']['nonfinite_or_nonpositive'], 1)
            self.assertEqual(len(info['window_supervised_fractions']), 2)
            with Image.open(training/info['preview']) as preview:
                self.assertEqual(preview.width, 3*104+2*PREVIEW_GAP)
                self.assertEqual(preview.getpixel((2*104+PREVIEW_GAP, PREVIEW_TOP)), (128,)*3)
            self.assertFalse(list(training.glob('*.npz')))
            metrics = json.loads((training/'metrics.json').read_text())
            self.assertEqual(metrics['valid_pixels'], a.size-1)
            self.assertEqual(metrics['evaluation']['split'], 'train')
            self.assertEqual(len(metrics['depth_bins']), 84)
            self.assertTrue((training/'depth_bins.png').exists())
            self.assertEqual(sum(b['valid_pixels'] for b in metrics['depth_bins']), a.size-1)
            train_row = json.loads((run/'tile_training.jsonl').read_text())
            self.assertEqual((train_row['updates'], train_row['windows'], train_row['overlapping_pairs']), (2, 4, 2))
            self.assertEqual('global_l1' in train_row, use_global)
            if use_global:
                self.assertGreater(train_row['global_l1'], 0.)
            self.assertAlmostEqual(train_row['loss'], train_row['depth_l1'] + .1 * train_row['depth_edge']
                                   + .05 * train_row['overlap_l1']
                                   + c['global_loss_weight'] * train_row.get('global_l1', 0), places=5)
            self.assertGreater(train_row['overlap_l1'], 0.)
            timing = [json.loads(line) for line in (run/'train_timing.jsonl').read_text().splitlines()]
            for batch in timing:
                self.assertEqual(batch['part_hw'], [42, 56])
                self.assertTrue(all(15 <= y <= 54 and 28 <= x <= 76 for y, x in batch['window_origins_yx']))
                self.assertGreater(batch['seconds']['tile_prepare'], 0)
                self.assertFalse(batch['tile_mmap_used'])
            epoch_time = json.loads((run/'epoch_timing.jsonl').read_text())
            self.assertEqual(epoch_time['updates'], 2)
            self.assertEqual(epoch_time['profiled_steps'], len(timing))
            self.assertEqual(epoch_time['preview_frames'], 1)
            self.assertEqual(epoch_time['train_eval_frames'], 1)
            self.assertEqual(epoch_time['validation_frames'], 1)
            self.assertAlmostEqual(epoch_time['total_s'], sum(epoch_time['seconds'].values()))
            for stage in ('training', 'preview', 'checkpoint', 'validation', 'train_eval', 'real'):
                self.assertGreater(epoch_time['seconds'][stage], 0)
            for stage in ('read_wait', 'tile_prepare'):
                self.assertAlmostEqual(epoch_time['training_host_s'][stage], sum(t['seconds'][stage] for t in timing))
            test = run/'test/epoch001'
            rates = json.loads((run/'learning_rates.jsonl').read_text())
            self.assertEqual(rates['metric_value'], json.loads((test/'metrics.json').read_text())['mae_m'])
            self.assertEqual(rates['lr_scheduler'], 'plateau')
            self.assertEqual(json.loads((test/'metrics.json').read_text())['valid_pixels'], a.size-1)
            with np.load(test/'0000_a.npz') as f:
                geom = json.loads(f['geometry_json'].item())
                self.assertEqual(geom['sensor_origin_yx'], [15, 28])
                self.assertEqual(geom['tile_plan']['grid_hw'], [3, 3])
                pred = f['depth_m']
            self.assertEqual(pred.shape, a.shape)
            np.testing.assert_array_equal(pred, tifffile.imread(run/'real/epoch001/0000_a_depth_m.tiff'))
            real = json.loads((run/'real/epoch001/tile_consistency.json').read_text())
            test_stats = json.loads((test/'metrics.json').read_text())['per_image'][0]['tile_consistency']
            self.assertEqual(real['global_depth']['use_global_depth'], use_global)
            self.assertEqual(real['per_image'][0]['all'], test_stats['all'])
            self.assertEqual(test_stats['all']['pairs'], 12)
            replay = dict(c, inference_checkpoint=str(run/'checkpoints/epoch_001.pt'))
            train_replay = standalone(dict(replay, standalone_eval_split='train', val_y='unused'))
            for key in ('mae_m', 'delta1', 'accuracy_3pct', 'detail', 'depth_bins'):
                self.assertEqual(train_replay[key], metrics[key])
            self.assertTrue((root/'out/evaluation_train/metrics.json').exists())
            self.assertFalse(list((root/'out/evaluation_train').glob('*.npz')))
            net, cfg, _ = inference_model(dict(replay, use_global_depth=not use_global), root/'weights.json')
            self.assertEqual(cfg['use_global_depth'], use_global)
            self.assertGreater(net.coord_embed.weight.abs().max().item(), 0)
            np.testing.assert_array_equal(reconstruct(net, a, cfg, 'cpu', meta=geom), pred)
            self.assertEqual(net.weight_load['loaded_numel'], net.weight_load['total_numel'])

    def test_sensor_prior_uses_physical_position_and_not_window_origin(self):
        c = self.c
        net = DepthModel(c, load_pretrained=False).eval()
        logged = []
        net.coord_embed.register_forward_pre_hook(lambda module, args: logged.append(args[0].clone()))
        with torch.no_grad():
            out = net.forward_tiles(torch.rand(2, 39, 51), [(10, 20), (10, 57)], (101, 201))
        self.assertEqual(tuple(out.shape), (2, 39, 51))
        coords = logged[0]
        self.assertEqual(tuple(coords.shape), (2, 2, 42, 56))
        torch.testing.assert_close(coords[0, :, 0, 0], torch.tensor([-.8, -.8]))
        torch.testing.assert_close(coords[0, :, :39, 37:51], coords[1, :, :39, :14])
        self.assertTrue((coords[..., 51:] == 0).all())

    def test_geometry_selection_and_legacy_transfer(self):
        c = self.c
        trained = dict(c, center_crop_hw=[90, 97], tile_hw=[56, 70], sensor_hw=[3672, 5496])
        current = dict(trained)
        resolve_inference_geometry(None, current, c)
        self.assertEqual((current['tile_hw'], current['center_crop_hw']), ([42, 56], None))
        self.assertEqual(current['sensor_hw'], [3672, 5496])
        resolve_inference_geometry(None, trained, dict(c, inference_geometry='checkpoint'))
        self.assertEqual((trained['tile_hw'], trained['center_crop_hw']), ([56, 70], [90, 97]))
        phase = dict(c, center_crop_hw=[1036, 2072])
        del phase['spatial_mode']
        resolve_inference_geometry(None, phase, c)
        self.assertEqual(phase['center_crop_hw'], [1036, 2072])
        with TemporaryDirectory() as tmp:
            net = torch.nn.Module()
            net.da = torch.nn.Linear(1, 1, bias=False)
            net.coord_embed = torch.nn.Linear(1, 1, bias=False)
            old = net.coord_embed.weight.detach().clone()
            path = str(Path(tmp)/'legacy.pt')
            torch.save(dict(config=phase, model={'da.weight': torch.ones(1, 1),
                                                 'coord_embed.weight': torch.ones(1, 1)}), path)
            report = load_training_weights(net, dict(c, checkpoint=path, da_weights=None))
            self.assertEqual(report['loaded_numel'], 1)
            torch.testing.assert_close(net.coord_embed.weight, old)

    def test_geometry_rejects_incompatible_settings(self):
        for key, wrong in [('training_input', 'prepared'), ('expected_hw', [56, 84]),
                           ('phase_mask_mode', 'learned'), ('overlap_hw', [42, 32]),
                           ('batch_size', 1), ('spatial_mode', 'unknown')]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_spatial(dict(self.c, **{key: wrong}), training=True)
        validate_spatial(dict(self.c, batch_size=1, overlap_loss_weight=0.), training=True)

    def test_sample_collisions_require_full_digest(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp)/'a', Path(tmp)/'b'
            a.write_bytes(bytes(64000))
            b.write_bytes(bytes(12000) + b'x' + bytes(51999))
            check_split_overlap([dict(image=a)], [(b, None)], self.c, True, True)
            b.write_bytes(a.read_bytes())
            with self.assertRaisesRegex(ValueError, 'Duplicate measurement'):
                check_split_overlap([dict(image=a)], [(b, None)], self.c, True, True)
