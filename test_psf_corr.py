"""End-to-end native tile tests, with no downloaded weights or user files."""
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
from reconstruct_real import inference_model, reconstruct
from settings import SETTINGS, validate_spatial
from train import add_corr_terms, optimizer_for, train


class CorrTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.c = dict(SETTINGS, depth_backend='psf_corr', device='cpu', psf_corr_width=8,
                      spatial_mode='tiles', tile_hw=[43, 57], overlap_hw=[12, 15],
                      batch_size=2, checkpoint=None, use_coordinate_prior=True,
                      freeze_encoder=False, use_refiner=False, psf_depth_bins=9,
                      use_global_depth=False, psf_texture_weight=0.)

    def test_gradients_and_native_shape(self):
        c = dict(self.c, checkpoint_psf_corr_activations=True)
        net = DepthModel(c)
        opt = optimizer_for(net, c)
        self.assertEqual({g['lr'] for g in opt.param_groups}, {c['lr_psf_corr']})
        self.assertEqual({id(p) for g in opt.param_groups for p in g['params']},
                         {id(p) for p in net.parameters()})
        for h, w in ((1, 1), (32, 44), (43, 57)):
            y = torch.rand(2, h, w)
            pred, aux = net.forward_tiles(y, [(1, 1), (20, 33)], (90, 100), return_aux=True)
            self.assertEqual(pred.shape, y.shape)
            self.assertEqual(aux['logits'].shape, (2, 9, (h+3)//4, (w+3)//4))
            self.assertTrue((pred > 0).all() and torch.isfinite(pred).all())
        gt = 2 + y
        valid = torch.ones_like(gt, dtype=torch.bool)
        terms = loss_terms(pred, gt, valid, c)
        add_corr_terms(terms, pred, gt, valid, aux, c)
        terms['loss'].backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        for mod in (net.psf_corr.encoder.scene[0], net.psf_corr.encoder.optics[0],
                    net.coord_embed, net.psf_corr.decoder.classify, net.psf_corr.decoder.refine):
            self.assertGreater(mod.weight.grad.abs().sum().item(), 0.)
        opt.step()

    def test_overview_does_not_use_rescaled_optics(self):
        net = DepthModel(dict(self.c, use_global_depth=True))
        with patch.object(net.psf_corr.encoder.bank, 'forward', side_effect=AssertionError):
            z = net.forward_global(torch.rand(15, 23), (73, 93), (2, 3), (75, 110))
            z.mean().backward()
        self.assertEqual(z.shape, (15, 23))
        self.assertIsNotNone(net.psf_corr.encoder.scene[0].weight.grad)
        self.assertIsNone(net.psf_corr.encoder.optics[0].weight.grad)

    def test_configuration_guards(self):
        for key, value in [('spatial_mode', 'phase'), ('use_refiner', True),
                           ('psf_depth_bins', 1), ('psf_texture_weight', .1)]:
            with self.assertRaisesRegex(ValueError, key):
                validate_spatial(dict(self.c, **{key: value}), training=True)
        with self.assertRaisesRegex(ValueError, 'inference_checkpoint'):
            inference_model(self.c, Path('unused'))
        with TemporaryDirectory() as tmp:
            pt = Path(tmp)/'old.pt'
            torch.save(dict(model={}, config=dict(depth_backend='psf_lite')), pt)
            with self.assertRaisesRegex(ValueError, 'psf_corr checkpoint'):
                DepthModel(dict(self.c, checkpoint=str(pt)))

    def test_train_and_replay(self):
        for paired, overview in ((False, False), (True, False), (True, True)):
            with self.subTest(paired=paired, overview=overview), TemporaryDirectory() as tmp:
                root = Path(tmp)
                c = dict(self.c, output=str(root/'out'), epochs=2, dataset_audit=False,
                         use_global_depth=overview, global_max_side=32, train_save_every=0,
                         real_each_epoch=True, train_eval_every=0, test_save_npz=True,
                         tile_mmap=True, tile_read_mode='bands', inference_batch_size=2,
                         train_prefetch=True)
                rng = np.random.default_rng(41)
                for split in ('train', 'val'):
                    a = rng.random((73, 93), dtype=np.float32)
                    z = 2 + a
                    z[3, 5] = np.nan
                    for suffix, values in (('_y', a), ('_depth', z)):
                        folder = root/(split+suffix)
                        folder.mkdir()
                        c[split+suffix] = str(folder)
                        tifffile.imwrite(folder/'frame.tiff', values)
                if paired:
                    folder = root/'alt'
                    folder.mkdir()
                    tifffile.imwrite(folder/'frame.tiff', rng.random(a.shape, dtype=np.float32))
                    c.update(psf_texture_weight=.1, psf_texture_y=str(folder),
                             psf_texture_depth=c['train_depth'])
                c['real_dir'] = c['val_y']
                run = train(c)
                logs = [json.loads(s) for s in (run/'tile_training.jsonl').read_text().splitlines()]
                self.assertEqual(len(logs), 2)
                for log in logs:
                    self.assertEqual(log['optimizer_steps'], 1)
                    self.assertEqual('texture_l1' in log, paired)
                    self.assertEqual('global_l1' in log, overview)
                    total = (log['depth_l1'] + .1*log['depth_edge'] + .05*log['overlap_l1']
                             + .3*log['flat_l1'] + .25*log['multiscale_l1'] + .1*log['bin_ce']
                             + .1*log.get('texture_l1', 0.) + .2*log.get('global_l1', 0.))
                    self.assertAlmostEqual(log['loss'], total, places=5)
                pt = str(run/'checkpoints/epoch_002.pt')
                report = DepthModel(dict(c, checkpoint=pt, strict_weight_load=True)).weight_load
                self.assertEqual(report['loaded_numel'], report['total_numel'])
                for key, value in [('psf_corr_lags', [2, 3, 5, 6]), ('depth_max', 10.)]:
                    with self.assertRaisesRegex(ValueError, key):
                        DepthModel(dict(c, checkpoint=pt, **{key: value}))
                net, cfg, _ = inference_model(dict(c, inference_checkpoint=pt), root/'loaded.json')
                with np.load(run/'test/epoch002/0000_frame.npz') as f:
                    expected = f['depth_m']
                real = tifffile.imread(run/'real/epoch002/0000_frame_depth_m.tiff')
                self.assertEqual(real.shape, a.shape)
                np.testing.assert_array_equal(real, expected)
                np.testing.assert_array_equal(reconstruct(net, a, cfg, 'cpu'), expected)


if __name__ == '__main__':
    unittest.main()
