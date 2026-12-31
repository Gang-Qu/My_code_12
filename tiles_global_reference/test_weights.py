"""CPU checks against actual ViT-S, using locally generated checkpoint fixtures."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import DepthModel
from reconstruct_real import sampling_rule
from settings import SETTINGS
from tiles_global_reference.weights import build_base, load_base
from tiles_region_joint.network import GrayTiles
from tiles_region_joint.run_tiles import MODEL_KEYS, SETTINGS as GRAY, VERSION


class BaseWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.arch = dict(SETTINGS, spatial_mode='tiles', encoder='vits', use_refiner=True,
                        use_coordinate_prior=True, attention_backend='sdpa', metric_max_depth=11.,
                        tile_hw=[42, 56], overlap_hw=[12, 14], checkpoint_da_activations=True,
                        da_weights='absent.pth', checkpoint='absent.pt')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(812)
            cls.model = DepthModel(cls.arch, load_pretrained=False).eval()
            cls.cfg = dict(SETTINGS, **GRAY, weights_kind='auto', pipeline='auto')
            cls.cfg.update(tile_hw=None, overlap_hw=None)
            cls.raw = cls.model.da.state_dict()
            cls.tiles = dict(config=cls.arch, rule=sampling_rule(cls.arch), model=cls.model.state_dict())
            sc = dict(cls.cfg, tile_hw=[38, 48], overlap_hw=[10, 14], cell_px=4, depth_max=8.)
            cls.joint = dict(version=VERSION, tiles_config=cls.arch, settings={k: sc[k] for k in MODEL_KEYS},
                             joint=GrayTiles(cls.model, sc).eval().state_dict())

    @torch.no_grad()
    def test_tiles_strict_single_read_and_restore(self):
        c = self.cfg.copy()
        legacy = self.arch.copy()
        for key in ('depth_backend', 'da_model_type'):
            del legacy[key]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'tiles.pt'
            torch.save(dict(self.tiles, config=legacy), path)
            with patch('torch.load', wraps=torch.load) as read:
                base, arch, report = load_base(c, path)
                read.assert_called_once_with(path, map_location='cpu', weights_only=True)
        self.assertEqual(c['pipeline'], 'tiles')
        self.assertEqual(c['tile_hw'], self.arch['tile_hw'])
        self.assertEqual(report['loaded_numel'], sum(p.numel() for p in base.parameters()))
        self.assertEqual(report['new_numel'], 0)
        self.assertFalse(base.checkpoint_activations)
        self.assertEqual(base.da.max_depth, 11.)
        recreated = build_base(c, arch)
        recreated.load_state_dict(base.state_dict(), strict=True)
        x = torch.rand(2, 37, 51)
        args = (x, [(3, 7), (20, 29)], [87, 103])
        torch.testing.assert_close(self.model.forward_tiles(*args), recreated.eval().forward_tiles(*args))

    def test_joint_full_or_local(self):
        for pipeline in ('auto', 'tiles'):
            with self.subTest(pipeline=pipeline):
                cfg = dict(self.cfg, pipeline=pipeline, tile_hw=[42, 56])
                with patch('torch.load', side_effect=AssertionError('must reuse provided state')):
                    net, _, report = load_base(cfg, 'unused.pt', state=self.joint)
                self.assertEqual(cfg['tile_hw'], [42, 56])
                self.assertEqual(cfg['overlap_hw'], [10, 14])
                self.assertIn('tile_hw', report['changes'])
                if pipeline == 'auto':
                    self.assertIsInstance(net, GrayTiles)
                    self.assertEqual(cfg['cell_px'], 4)
                    self.assertEqual(cfg['depth_max'], 8.)
                    self.assertEqual(cfg['pipeline'], 'joint')
                    self.assertEqual(report['skipped_source_numel'], 0)
                    torch.testing.assert_close(net.local[-1].weight,self.joint['joint']['local.2.weight'])
                else:
                    self.assertIsInstance(net, DepthModel)
                    self.assertGreater(report['skipped_source_numel'], 0)
                    self.assertEqual(cfg['cell_px'], self.cfg['cell_px'])
                    torch.testing.assert_close(net.coord_embed.weight, self.model.coord_embed.weight)
                self.assertEqual(report['loaded_numel'], report['total_numel'])

    def test_tiles_to_joint(self):
        net, _, report = load_base(dict(self.cfg, pipeline='joint'), 'tiles.pt', self.tiles)
        self.assertIsInstance(net, GrayTiles)
        self.assertGreater(report['new_numel'], 0)
        self.assertEqual(report['loaded_numel'], sum(p.numel() for p in net.tiles.parameters()))
        self.assertEqual(report['total_numel'], sum(p.numel() for p in net.parameters()))

    def test_official_formats_use_explicit_head_and_preserve_relative_calibration(self):
        for kind in ('relative', 'metric'):
            cfg = dict(self.cfg, da_model_type=kind, metric_max_depth=15., encoder='vits')
            raw = self.raw if kind == 'metric' else {'state_dict': self.raw}
            base, _, report = load_base(cfg, 'official.pth', raw)
            self.assertEqual(cfg['pipeline'], 'tiles')
            self.assertEqual(report['weights_kind'], 'official')
            self.assertEqual(report['loaded_numel'], sum(p.numel() for p in base.da.parameters()))
            self.assertEqual(base.da.max_depth, 15. if kind == 'metric' else None)
            if kind == 'relative':
                self.assertIsInstance(base.da.depth_head.scratch.output_conv2[-1],torch.nn.ReLU)
                base.calibration.bias.data.fill_(-2.5)
                checkpoint = dict(self.tiles, config=dict(self.arch, da_model_type=kind, use_refiner=False),
                                  model=base.state_dict())
                restored, _, _ = load_base(self.cfg.copy(), 'relative.pt', checkpoint)
                self.assertEqual(restored.calibration.bias.item(), -2.5)

    def test_invalid_weights_early_failure(self):
        for ck, message in [(dict(self.tiles, rule='other'), 'rule'),
                            (dict(self.joint, version='other'), 'tiles-gray'),
                            (dict(self.tiles, config=dict(self.arch, spatial_mode='phase')), 'spatial_mode'),
                            (dict(self.tiles, config=dict(self.arch, depth_backend='yolo')), 'depth_backend')]:
            with self.assertRaisesRegex(ValueError, message):
                load_base(self.cfg.copy(), 'invalid.pt', ck)
        with self.assertRaisesRegex(ValueError, 'weights_kind'):
            load_base(dict(self.cfg, weights_kind='joint'), 'tiles.pt', self.tiles)
        with self.assertRaisesRegex(RuntimeError, 'Missing key'):
            load_base(self.cfg.copy(), 'partial.pt', dict(self.tiles, model={}))


if __name__ == '__main__':
    unittest.main()
