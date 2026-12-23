import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile
import torch

from model import DepthModel
from reconstruct_real import inference_model, reconstruct
from settings import SETTINGS, validate_spatial
from train import optimizer_for, train


class LiteTests(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, old)
        self.c = dict(SETTINGS, depth_backend='psf_lite', psf_lite_width=8, device='cpu',
                      spatial_mode='tiles', tile_hw=[43, 57], overlap_hw=[12, 15],
                      da_weights='unused', yolo_n_weights='unused', freeze_da=True,
                      batch_size=2, checkpoint=None, use_coordinate_prior=True)

    def test_native_shapes_gradients_and_optimizer(self):
        net = DepthModel(self.c)
        self.assertEqual(net.weight_load['loaded_numel'], 0)
        opt = optimizer_for(net, self.c)
        self.assertEqual({g['lr'] for g in opt.param_groups}, {self.c['lr_psf_lite']})
        self.assertEqual({id(p) for g in opt.param_groups for p in g['params']},
                         {id(p) for p in net.parameters()})
        for shape in [(1, 1), (32, 48), (43, 57)]:
            image = torch.rand(2, *shape)
            depth = net.forward_tiles(image, [(2, 3), (10, 17)], [110, 132])
            self.assertEqual(depth.shape, image.shape)
            self.assertTrue(torch.isfinite(depth).all() and (depth > 0).all())
        depth.mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in net.parameters()))
        self.assertGreater(net.coord_embed.weight.grad.abs().sum().item(), 0)
        opt.step()

    def test_global_and_legacy_phase(self):
        c = dict(self.c, use_global_depth=True, global_max_side=32)
        validate_spatial(c, training=True)
        net = DepthModel(c)
        a = np.random.default_rng(1).random((75, 89), dtype=np.float32)
        coarse = net.forward_global(torch.from_numpy(a[:23, :31]), a.shape, (1, 2), (80, 92))
        coarse.mean().backward()
        self.assertIsNotNone(net.psf_lite.encoder.stem.weight.grad)
        self.assertEqual(reconstruct(net.eval(), a, c, 'cpu').shape, a.shape)
        phase = dict(self.c, spatial_mode='phase', phase_grid_xy=[2, 2],
                     phase_mask_mode='regular', use_coordinate_prior=False)
        legacy = DepthModel(phase)
        result = legacy.forward_frame(torch.from_numpy(a), 2)
        self.assertEqual(result.shape, a.shape)
        result.mean().backward()

    def test_checkpoint_and_settings_guards(self):
        with self.assertRaisesRegex(ValueError, 'inference_checkpoint'):
            inference_model(self.c, Path('unused'))
        with self.assertRaisesRegex(ValueError, 'freeze'):
            DepthModel(dict(self.c, freeze_encoder=True))
        with self.assertRaisesRegex(ValueError, 'lr_psf_lite'):
            optimizer_for(DepthModel(self.c), dict(self.c, lr_psf_lite=0))
        with self.assertRaisesRegex(ValueError, 'tile_mmap'):
            validate_spatial(dict(self.c, tile_mmap='False'), training=True)
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/'weights.pt'
            torch.save(dict(model={}, config=dict(depth_backend='da')), f)
            with self.assertRaisesRegex(ValueError, 'psf_lite checkpoint'):
                DepthModel(dict(self.c, checkpoint=f))

    def test_two_epoch_training_full_frame_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = dict(self.c, output=str(root/'out'), epochs=2, dataset_audit=False,
                     inference_batch_size=2, real_each_epoch=True, train_eval_every=0,
                     test_save_npz=True, tile_mmap=True, train_prefetch=True)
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
            c['real_dir'] = c['val_y']
            run = train(c)
            timing = [json.loads(r) for r in (run/'epoch_timing.jsonl').read_text().splitlines()]
            self.assertEqual([r['mapped_updates'] for r in timing], [0, 1])
            self.assertEqual([r['updates'] for r in timing], [1, 1])
            pt = str(run/'checkpoints/epoch_002.pt')
            resumed = DepthModel(dict(c, checkpoint=pt, strict_weight_load=True))
            self.assertEqual(resumed.weight_load['loaded_numel'], resumed.weight_load['total_numel'])
            with self.assertRaisesRegex(ValueError, 'psf_lite_width'):
                DepthModel(dict(c, checkpoint=pt, psf_lite_width=16))
            net, cfg, _ = inference_model(dict(c, inference_checkpoint=pt), root/'loaded.json')
            with np.load(run/'test/epoch002/0000_frame.npz') as f:
                expected = f['depth_m']
            real = tifffile.imread(run/'real/epoch002/0000_frame_depth_m.tiff')
            self.assertEqual(real.shape, a.shape)
            np.testing.assert_array_equal(real, expected)
            np.testing.assert_array_equal(reconstruct(net, a, cfg, 'cpu'), expected)


if __name__ == '__main__':
    unittest.main()
