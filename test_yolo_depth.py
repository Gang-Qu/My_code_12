import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from model import DepthModel
from reconstruct_real import load_checkpoint, sampling_rule
from settings import SETTINGS
from train import optimizer_for


class OptionalBackendTest(unittest.TestCase):
    def test_da_import_and_tile_prediction_without_yolo(self):
        spec = importlib.util.spec_from_file_location('isolated_model', Path(__file__).with_name('model.py'))
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'yolo_depth': None, 'ultralytics': None}), patch.object(sys, 'path', sys.path.copy()):
            spec.loader.exec_module(module)
            c = dict(SETTINGS, depth_backend='da', device='cpu')
            net = module.DepthModel(c, load_pretrained=False).eval()
            with torch.no_grad():
                z = net.forward_tiles(torch.ones(1, 42, 56), [(0, 0)], (42, 56))
            self.assertEqual(tuple(z.shape), (1, 42, 56))
            self.assertTrue(torch.isfinite(z).all())
            with self.assertRaisesRegex(ModuleNotFoundError, "depth_backend='yolo'.*yolo_depth.py"):
                module.DepthModel(dict(c, depth_backend='yolo'), load_pretrained=False)


@unittest.skipUnless(importlib.util.find_spec('ultralytics'), 'optional YOLO dependency')
class YoloDepthTest(unittest.TestCase):
    def test_n_and_s_calibration_gradients_and_portable_checkpoint(self):
        from ultralytics import YOLO
        torch.set_num_threads(2)
        for size in ('n', 's'):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                weights = root / 'custom-name.pt'
                source = YOLO(f'yolo26{size}-depth.yaml', task='depth')
                source.model.model[-1].cal_b.fill_(-0.25)
                source.save(str(weights))
                reference = YOLO(str(weights)).model.float().eval()
                c = dict(SETTINGS, depth_backend='yolo', yolo_size=size,
                         da_weights='/does/not/exist', phase_grid_xy=[2, 1],
                         phase_mask_mode='learned', use_coordinate_prior=True, use_refiner=True,
                         strict_weight_load=True, checkpoint_yolo_activations=True,
                         **{f'yolo_{size}_weights': str(weights)})
                net = DepthModel(c).train()
                self.assertEqual(net.weight_load['final_yolo_source'], f'yolo_{size}_weights')
                self.assertFalse(hasattr(net, 'da'))
                parts = torch.rand(2, 39, 67)
                with torch.no_grad():
                    padded = F.pad(parts[:, None], (0, 29, 0, 25)).expand(-1, 3, -1, -1)
                    ref = F.interpolate(reference(padded), size=(64, 96), mode='bilinear',
                                        align_corners=True)[:, 0, :39, :67]
                pos = torch.zeros(2, 39, 67, 2, dtype=torch.long)
                torch.testing.assert_close(net.predict_parts(parts, pos, (39, 134)), ref)
                image = torch.rand(41, 87)
                opt = optimizer_for(net, c)
                params = [id(p) for group in opt.param_groups for p in group['params']]
                self.assertCountEqual(params, [id(p) for p in net.parameters() if p.requires_grad])
                out = net.forward_frame(image, 1)
                self.assertEqual(out.shape, image.shape)
                out.mean().backward()
                for param in (net.yolo.model[0].conv.weight, net.coord_embed.weight,
                              net.yolo.model[-1].head[-1].weight):
                    self.assertGreater(param.grad.abs().sum().item(), 0)
                opt.step()
                with torch.no_grad():
                    expected = net.eval().forward_frame(image, 1)
                ck = root / 'epoch.pt'
                torch.save(dict(config=c, rule=sampling_rule(c), model=net.state_dict()), ck)
                weights.unlink()
                replay, config = load_checkpoint(ck, 'cpu')
                self.assertEqual(config['yolo_size'], size)
                with torch.no_grad():
                    torch.testing.assert_close(replay.forward_frame(image, 1), expected)

    def test_wrong_scale_is_diagnosed(self):
        from ultralytics import YOLO
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'custom.pt'
            YOLO('yolo26n-depth.yaml', task='depth').save(str(path))
            c = dict(SETTINGS, depth_backend='yolo', yolo_size='s', yolo_s_weights=str(path))
            with self.assertRaisesRegex(ValueError, 'yolo_size'):
                DepthModel(c)

    def test_standalone_inference_from_settings(self):
        from ultralytics import YOLO
        from reconstruct_real import inference_model
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'official.pt'
            YOLO('yolo26n-depth.yaml', task='depth').save(str(path))
            c = dict(SETTINGS, device='cpu', depth_backend='yolo', yolo_size='n',
                     yolo_n_weights=str(path), checkpoint='training-only.pt')
            net, config, label = inference_model(c, Path(tmp)/'weight_load.json')
            self.assertFalse(net.training)
            self.assertEqual((config['depth_backend'], label), ('yolo', 'pretrained'))
            ck = Path(tmp) / 'epoch.pt'
            net.yolo.model[-1].cal_b.fill_(0.5)
            torch.save(dict(config=config, rule=sampling_rule(config), model=net.state_dict()), ck)
            for priority, value in ((True, 0.), (False, 0.5)):
                selected = DepthModel(dict(c, checkpoint=str(ck), yolo_weight_priority=priority,
                                           freeze_encoder=True))
                self.assertAlmostEqual(selected.yolo.model[-1].cal_b.item(), value)
                encoder, decoder = selected.encoder_decoder()
                self.assertFalse(any(p.requires_grad for p in encoder.parameters()))
                self.assertTrue(any(p.requires_grad for p in decoder.parameters()))
            path.unlink()
            net, config, label = inference_model(dict(c, depth_backend='da', inference_checkpoint=str(ck)),
                                                 Path(tmp)/'reload.json')
            self.assertEqual((net.backend, label), ('yolo', 'epoch'))
