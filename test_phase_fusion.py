"""Native optical support, phase permutations, and end-to-end DA compatibility."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
import torch

import sampling
from model import DepthModel
from phase_fusion import PhaseFusion, _cell_xy
from reconstruct_real import inference_model, reconstruct, sampling_rule
from settings import SETTINGS, validate_spatial
from train import optimizer_for, train


class PhaseFusionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        masks = patch.object(sampling, 'MASK_DIR', self.root/'masks')
        masks.start()
        self.addCleanup(masks.stop)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        torch.manual_seed(17)
        self.c = dict(SETTINGS, spatial_mode='phase', phase_arch='fusion', phase_mask_mode='fixed',
                      device='cpu', amp=False, batch_size=3, inference_batch_size=3,
                      phase_grid_xy=[3, 2], phase_refine_rows=32, training_input='raw',
                      expected_hw=None, center_crop_hw=None, use_coordinate_prior=True, use_refiner=False,
                      depth_backend='da', da_model_type='metric', encoder='vits',
                      checkpoint=None, train_depth_policy='clip', freeze_da=False, freeze_encoder=False)

    def test_identity_real_dpt_and_sensor_position(self):
        for mode, kind in [('fixed', 'metric'), ('regular', 'relative')]:
            with self.subTest(mode=mode):
                c = dict(self.c, phase_mask_mode=mode, da_model_type=kind)
                net = DepthModel(c, load_pretrained=False).eval()
                frame = torch.rand(43, 65)
                with torch.no_grad():
                    z, coords = net.forward_frame(frame, 3, return_coords=True)
                    y = torch.from_numpy(sampling.gather(frame.numpy(), coords.numpy()))
                    direct = net._predict_all_parts(y, coords, frame.shape, 3)
                    expected = sampling.restore(direct, coords, frame.shape)
                    self.assertTrue(torch.equal(z, expected))
                    self.assertEqual(z.shape, frame.shape)
                    self.assertEqual((coords[..., 0] >= 0).sum(), frame.numel())
                    seen = []
                    hook = net.coord_embed.register_forward_pre_hook(lambda m, v: seen.append(v[0]))
                    net.forward_frame(frame, 3, sensor_origin_yx=(8, 18), sensor_hw=(108, 250))
                    hook.remove()
                    normalized = 2*(coords.float()+torch.tensor([8, 18]))/torch.tensor([107, 249])-1
                    normalized[coords < 0] = 0
                    actual = torch.cat(seen)[:, :, :y.shape[1], :y.shape[2]].permute(0, 2, 3, 1)
                    torch.testing.assert_close(actual, normalized)
                del net

    def test_feature_inverse_drops_only_padded_slots(self):
        net = DepthModel(self.c, load_pretrained=False).eval()
        y = torch.arange(37*67, dtype=torch.float32).reshape(37, 67)
        def artificial(x, pos, hw, **kwargs):
            return x, torch.stack([x, x+11, x+22, x+33], -1)
        def verify(z, image, features, *args):
            self.assertTrue(torch.equal(image, z))
            for n in range(4):
                self.assertTrue(torch.equal(features[:,:,n], image+11*n))
            return z
        with patch.object(net, 'predict_parts', side_effect=artificial), \
                patch.object(net.phase_fusion, 'forward', side_effect=verify):
            z = net.forward_frame(y, 4)
            self.assertTrue(torch.equal(z, y))

    def test_strips_match_unstriped_output_and_gradient(self):
        for bank in (True, False):
            c = dict(self.c, phase_use_corr=bank, use_coordinate_prior=bank)
            head = PhaseFusion(c, 32).train()
            torch.nn.init.normal_(head.correct[-1].weight, std=.05)
            if bank:
                torch.nn.init.normal_(head.direction[-1].weight, std=.1)
            h, w = 269, 67
            y = torch.rand(h, w)
            d = torch.rand(h, w, requires_grad=True)
            f = torch.rand(h, w, 4, requires_grad=True)
            origin, sensor = (21, 39), (3672, 5496)
            xy = _cell_xy(y.shape, origin, sensor, y.device)
            torch.testing.assert_close(xy[0, :, -1, -1], torch.tensor(
                [2*(origin[0]+268)/3671-1, 2*(origin[1]+65)/5495-1]))
            full = head(d, y, f, origin, sensor, 0, False)
            weight = torch.randn_like(full)
            params = (d, f, head.context[0].weight)
            grads = torch.autograd.grad((full*weight).sum(), params)
            strips = head(d, y, f, origin, sensor, 48, True)
            torch.testing.assert_close(strips, full, atol=2e-6, rtol=2e-5)
            for a, b in zip(grads, torch.autograd.grad((strips*weight).sum(), params)):
                torch.testing.assert_close(a, b, atol=5e-5, rtol=2e-4)
            # Corrections must span other phases and distances beyond the old 7x7 head.
            f_grad = torch.autograd.grad(head(d, y, f, origin, sensor, 0, False)[100, 35], f)[0]
            self.assertGreater(f_grad[101, 35].abs().sum().item(), 0.)
            self.assertGreater(f_grad[113:122].abs().sum().item(), 0.)

    def test_gradients_after_startup_and_optimizer(self):
        net = DepthModel(self.c, load_pretrained=False).train()
        self.assertTrue(net.checkpoint_activations)
        opt = optimizer_for(net, self.c)
        params = [p for group in opt.param_groups for p in group['params']]
        self.assertEqual(len(params), len(set(map(id, params))))
        self.assertSetEqual(set(map(id, params)), {id(p) for p in net.parameters() if p.requires_grad})
        self.assertEqual(opt.param_groups[-1]['lr'], self.c['lr_phase_fusion'])
        x = torch.rand(55, 67)
        for i in range(2):
            opt.zero_grad(set_to_none=True)
            z, coarse = net.forward_frame(x, 3, return_aux=True)
            self.assertEqual(torch.equal(z, coarse), i == 0)
            (z-2).abs().mean().backward()
            if i == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
        fusion = net.phase_fusion
        for layer in [fusion.compress, fusion.correct[-1], fusion.context[0], fusion.direction[0],
                      net.coord_embed, net.da.depth_head.scratch.output_conv1, net.da.pretrained.patch_embed.proj]:
            g = layer.weight.grad
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g.abs().sum().item(), 0.)

    def test_legacy_zero_rate_freezes_learned_layout(self):
        cfg = dict(self.c, phase_arch='legacy', phase_mask_mode='learned', mask_tile_hw=[2, 3], lr_mask=0.)
        net = DepthModel(cfg, load_pretrained=False)
        frozen = list(net.mask.parameters())
        self.assertTrue(frozen and not any(p.requires_grad for p in frozen))
        opt = optimizer_for(net, cfg)
        self.assertNotIn(0., [g['lr'] for g in opt.param_groups])
        y = torch.rand(31, 43)
        net.train()
        with patch.object(net.mask, 'route', wraps=net.mask.route) as route:
            pred = net.forward_frame(y, 3)
            self.assertEqual(route.call_count, 1)
            self.assertFalse(route.call_args.args[0].is_floating_point())
        pred.mean().backward()
        self.assertIsNotNone(net.coord_embed.weight.grad)
        self.assertTrue(all(p.grad is None for p in frozen))
        with torch.no_grad():
            torch.testing.assert_close(pred, net.eval().forward_frame(y, 3))
        with self.assertRaisesRegex(ValueError, 'inference_checkpoint'):
            inference_model(cfg, self.root/'unused')

    def test_guards(self):
        for key, value in [('phase_arch', 'bad'), ('phase_mask_mode', 'learned'), ('spatial_mode', 'tiles'),
                           ('depth_backend', 'psf_dpt'), ('expected_hw', [64, 128]), ('use_refiner', True),
                           ('phase_refine_rows', 19), ('phase_aux_weight', -1.), ('phase_use_corr', 'no'),
                           ('phase_fusion_width', 0), ('lr_phase_fusion', 0.), ('training_input', 'prepared')]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_spatial(dict(self.c, **{key:value}), training=True)
        with self.assertRaisesRegex(ValueError, 'inference_checkpoint'):
            inference_model(self.c, self.root/'unused')

    def test_transfer_preserves_only_sensor_based_coordinate_projection(self):
        current = dict(self.c, checkpoint=str(self.root/'existing.pt'), da_weights='',
                       strict_weight_load=False, da_weight_priority=False)
        source = DepthModel(dict(SETTINGS, depth_backend='da'), load_pretrained=False)
        with torch.no_grad():
            source.coord_embed.weight.fill_(.03125)
        for mode in ('tiles', 'phase'):
            previous = dict(SETTINGS, spatial_mode=mode, depth_backend='da', use_coordinate_prior=True)
            previous.pop('phase_arch', None)
            torch.save(dict(model=source.state_dict(), config=previous,
                            rule=sampling_rule(previous)), current['checkpoint'])
            net = DepthModel(current)
            self.assertTrue(torch.equal(net.da.depth_head.scratch.output_conv1.weight,
                                        source.da.depth_head.scratch.output_conv1.weight))
            self.assertEqual(torch.count_nonzero(net.coord_embed.weight).item() > 0, mode == 'tiles')
            missing = sum(p.numel() for p in net.phase_fusion.parameters())
            if mode == 'phase':
                missing += net.coord_embed.weight.numel()
            self.assertEqual(net.weight_load['skipped_numel'], missing)
            del net

    def test_train_and_replay_cropped_sensor(self):
        c = dict(self.c, epochs=1, output=str(self.root/'out'), train_save_every=1,
                 real_each_epoch=True, train_eval_every=1, center_crop_hw=[45, 65], freeze_encoder=True,
                 test_save_npz=True, report_test_endpoints=True, profile_train_steps=1,
                 sensor_hw=[140, 230], sim_origin_xy=[42, 23], real_origin_xy=[42, 23],
                 save_sampling_preview=True)
        da = DepthModel(c, load_pretrained=False)
        torch.save(da.da.state_dict(), self.root/'da.pth')
        del da
        c['da_weights'] = str(self.root/'da.pth')
        gen = np.random.default_rng(17)
        for name in ['train','val']:
            y = gen.random((49, 73), dtype=np.float32)
            z = 2 + y
            z[2], z[3], z[4] = .2, 12., np.nan
            for suffix, value in [('_y', y), ('_depth', z)]:
                folder = self.root/(name+suffix)
                folder.mkdir()
                c[name+suffix] = str(folder)
                tifffile.imwrite(folder/'a.tiff', value)
        c['real_dir'] = c['val_y']
        run = train(c)
        line = json.loads((run/'phase_training.jsonl').read_text())
        self.assertEqual(line['optimizer_steps'], 1)
        self.assertEqual(line['train_depth_policy'], 'clip')
        self.assertAlmostEqual(line['loss'], line['depth_l1'] + .1*line['depth_edge'] +
                               c['phase_aux_weight']*line['phase_base_l1'], places=5)
        for split in ('train', 'test'):
            report = json.loads((run/split/'epoch001/metrics.json').read_text())
            self.assertEqual(report['valid_pixels'], 42*65)
        self.assertEqual(report['out_of_range']['above']['pixels'], 65)
        with np.load(run/'test/epoch001/0000_a.npz') as data:
            expected = data['depth_m']
            info = json.loads(str(data['geometry_json']))
            self.assertEqual(info['sensor_origin_yx'], [24, 45])
            self.assertEqual(info['phase_arch'], 'fusion')
        real = tifffile.imread(run/'real/epoch001/0000_a_depth_m.tiff')
        np.testing.assert_array_equal(real, expected)
        cfg = dict(c, inference_checkpoint=str(run/'checkpoints/epoch_001.pt'), phase_grid_xy=[8, 8])
        net, replay, _ = inference_model(cfg, self.root/'loaded.json')
        self.assertEqual(replay['phase_grid_xy'], [3, 2])
        self.assertEqual(net.weight_load['loaded_numel'], net.weight_load['total_numel'])
        np.testing.assert_array_equal(reconstruct(net, y[2:47, 4:69], replay, 'cpu', meta=info), expected)
        with self.assertRaisesRegex(ValueError, 'phase_grid_xy'):
            inference_model(dict(cfg, inference_geometry='settings'), self.root/'invalid.json')


if __name__ == '__main__':
    unittest.main()
