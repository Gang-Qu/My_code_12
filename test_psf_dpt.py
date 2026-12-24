"""Independent native tile, training, endpoint reporting and replay checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
import torch

from metrics import loss_terms
from model import DepthModel
from reconstruct_real import inference_model, reconstruct, sampling_rule
from settings import SETTINGS, validate_spatial
from train import add_corr_terms, optimizer_for, train


class DPTTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.c = dict(SETTINGS, depth_backend='psf_dpt', device='cpu', psf_dpt_width=8,
                      psf_depth_bins=9, spatial_mode='tiles', tile_hw=[43, 57], overlap_hw=[12, 15],
                      batch_size=2, checkpoint=None, use_coordinate_prior=True, use_refiner=False,
                      use_global_depth=False, psf_texture_weight=0., train_depth_policy='clip')

    def test_native_gradients_and_optional_coarse_head(self):
        c = dict(self.c, checkpoint_psf_dpt_activations=True)
        net = DepthModel(c)
        opt = optimizer_for(net, c)
        self.assertEqual({g['lr'] for g in opt.param_groups}, {c['lr_psf_dpt']})
        self.assertEqual({id(p) for g in opt.param_groups for p in g['params']},
                         {id(p) for p in net.parameters()})
        origins, sensor = [(1, 1), (20, 33)], (90, 100)
        for h, w in ((1, 1), (32, 44), (43, 57)):
            y = torch.rand(2, h, w)
            pred, aux = net.forward_tiles(y, origins, sensor, return_aux=True)
            self.assertEqual(pred.shape, y.shape)
            self.assertEqual(aux['logits'].shape, (2, 9, (h+3)//4, (w+3)//4))
            self.assertTrue((pred > 0).all() and torch.isfinite(pred).all())
        valid = torch.ones_like(y, dtype=torch.bool)
        terms = loss_terms(pred, 2 + y, valid, c)
        add_corr_terms(terms, pred, 2 + y, valid, aux, c)
        terms['loss'].backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        enc, dec = net.encoder_decoder()
        for module in (enc.stem[0], enc.optics[0], enc.transformer[0].qkv,
                       net.coord_embed, dec.classify, dec.regress[-1]):
            self.assertGreater(module.weight.grad.abs().sum().item(), 0.)
        opt.step()
        net.eval()
        with torch.no_grad():
            z, aux = net.forward_tiles(y, origins, sensor, return_aux=True)
            dec.classify.bias[0].add_(100.)
            out, moved = net.forward_tiles(y, origins, sensor, return_aux=True)
            self.assertFalse(torch.allclose(aux['coarse_m'], moved['coarse_m']))
            self.assertTrue(torch.equal(z, out))
            with patch.object(dec.classify, 'forward', side_effect=AssertionError):
                self.assertTrue(torch.equal(z, net.forward_tiles(y, origins, sensor)))

    def test_global_guide_and_guards(self):
        net = DepthModel(dict(self.c, use_global_depth=True))
        with patch.object(net.psf_dpt.encoder.bank, 'forward', side_effect=AssertionError):
            z = net.forward_global(torch.rand(15, 23), (73, 93), (2, 3), (75, 110))
            z.mean().backward()
        self.assertEqual(z.shape, (15, 23))
        self.assertIsNone(net.psf_dpt.encoder.optics[0].weight.grad)
        plain = DepthModel(dict(self.c, psf_dpt_use_corr=False))
        self.assertIsNone(plain.psf_dpt.encoder.bank)
        for key, val in [('psf_dpt_width', 5), ('psf_dpt_use_corr', 1),
                         ('use_refiner', True), ('spatial_mode', 'phase')]:
            with self.assertRaisesRegex(ValueError, key):
                validate_spatial(dict(self.c, **{key: val}), training=True)
        with self.assertRaisesRegex(ValueError, 'inference_checkpoint'):
            inference_model(self.c, Path('unused'))

    def test_da_legacy_tile_checkpoint_with_optional_bias(self):
        c = dict(self.c, depth_backend='da', tile_hw=[42, 56], overlap_hw=[14, 14],
                 inference_batch_size=2, inference_geometry='checkpoint')
        for key in ('tile_bias_strength', 'tile_bias_limit_m', 'report_test_endpoints', 'train_depth_policy'):
            c.pop(key)
        net = DepthModel(c, load_pretrained=False).eval()
        a = np.random.default_rng(3).random((72, 90), dtype=np.float32)
        expected = reconstruct(net, a, c, 'cpu')
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'old.pt'
            torch.save(dict(model=net.state_dict(), config=c, rule=sampling_rule(c)), path)
            del net
            for strength in (0., .5):
                cfg = dict(c, inference_checkpoint=str(path), tile_bias_strength=strength)
                replay, options, _ = inference_model(cfg, Path(tmp)/'load.json')
                meta = dict(sensor_origin_yx=[0, 0], sensor_hw=a.shape)
                out = reconstruct(replay, a, options, 'cpu', meta=meta)
                if not strength:
                    np.testing.assert_array_equal(out, expected)
                else:
                    self.assertTrue(np.isfinite(out).all())
                    self.assertGreater(meta['tile_consistency']['bias_fit']['pairs'], 0)
                del replay

    def test_clip_metrics_and_full_image_checkpoint_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = dict(self.c, output=str(root/'out'), epochs=2, dataset_audit=False,
                     real_each_epoch=True, train_save_every=1, train_eval_every=1,
                     tile_mmap=True, tile_read_mode='bands', train_prefetch=True,
                     profile_tile_steps_per_epoch=1, inference_batch_size=2, test_save_npz=True,
                     report_tile_consistency=True, tile_bias_strength=.5, report_test_endpoints=True)
            rng = np.random.default_rng(41)
            for split in ('train', 'val'):
                a = rng.random((73, 93), dtype=np.float32)
                z = 1 + a
                z[0], z[1], z[2] = .2, 12., np.nan
                for suffix, values in (('_y', a), ('_depth', z)):
                    folder = root/(split+suffix)
                    folder.mkdir()
                    c[split+suffix] = str(folder)
                    tifffile.imwrite(folder/'frame.tiff', values)
            c['real_dir'] = c['val_y']
            run = train(c)
            logs = [json.loads(s) for s in (run/'tile_training.jsonl').read_text().splitlines()]
            self.assertEqual([r['optimizer_steps'] for r in logs], [1, 1])
            self.assertEqual(logs[-1]['train_depth_policy'], 'clip')
            preview = json.loads((run/'train/epoch002/previews.jsonl').read_text())
            self.assertEqual(preview['train_clipped_pixels'], 2*93)
            self.assertEqual(preview['train_supervised_pixels'], 72*93)
            with np.load(run/'test/epoch002/0000_frame.npz') as f:
                expected = f['depth_m']
            for split in ('train', 'test'):
                report = json.loads((run/split/'epoch002/metrics.json').read_text())
                self.assertEqual(report['valid_pixels'], 70*93)
                if split == 'train':
                    self.assertNotIn('out_of_range', report)
            for row, name, bound in [(0, 'below', c['depth_min']), (1, 'above', c['depth_max'])]:
                side = report['out_of_range'][name]
                self.assertEqual(side['pixels'], 93)
                self.assertAlmostEqual(side['mae_to_endpoint_m'],
                                       np.abs(expected[row]-bound).mean(dtype=np.float64), places=6)
            self.assertGreater(report['per_image'][0]['tile_consistency']['bias_fit']['pairs'], 0)
            pt = str(run/'checkpoints/epoch_002.pt')
            weights = DepthModel(dict(c, checkpoint=pt, strict_weight_load=True)).weight_load
            self.assertEqual(weights['loaded_numel'], weights['total_numel'])
            for key, value in [('psf_dpt_use_corr', False), ('psf_dpt_width', 16),
                               ('psf_corr_lags', [2, 3, 5, 6]), ('depth_max', 10.)]:
                with self.assertRaisesRegex(ValueError, key):
                    DepthModel(dict(c, checkpoint=pt, **{key: value}))
            net, cfg, _ = inference_model(dict(c, inference_checkpoint=pt), root/'loaded.json')
            real = tifffile.imread(run/'real/epoch002/0000_frame_depth_m.tiff')
            np.testing.assert_array_equal(real, expected)
            np.testing.assert_array_equal(reconstruct(net, a, cfg, 'cpu'), expected)
            _, off, _ = inference_model(dict(c, inference_checkpoint=pt, tile_bias_strength=0.),
                                        root/'off.json')
            self.assertEqual(off['tile_bias_strength'], 0.)


if __name__ == '__main__':
    unittest.main()
