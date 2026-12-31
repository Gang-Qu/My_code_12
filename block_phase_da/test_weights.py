"""CPU checks with actual ViT-S tensors, no pretrained weights required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from block_phase_da.weights import GEOMETRY, VERSION, load_da
from model import DepthModel
from settings import SETTINGS


class TestWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.cfg = dict(SETTINGS, checkpoint='test.pt', resume=False, stage=1, mode='train',
                       block_hw=[28, 28], grid_xy=[4, 3], decode_hw=[224, 224],
                       decode_overlap_hw=[56, 56], encoder='vits', train_da='decoder',
                       da_model_type='metric', metric_max_depth=20., use_coordinate_prior=True,
                       depth_backend='da', spatial_mode='tiles', phase_arch='legacy',
                       phase_mask_mode='regular', use_refiner=False)
        cls.src = DepthModel(cls.cfg, load_pretrained=False)
        with torch.no_grad():
            cls.src.coord_embed.weight.fill_(.01)

    def load(self, ck, **options):
        with patch('torch.load', return_value=ck):
            model, arch, report, state = load_da(dict(self.cfg, **options), 'cpu')
        json.dumps([report, arch])
        self.assertEqual(sum(p.numel() for p in model.parameters()), report['total_numel'])
        return model, arch, report, state

    def test_official_and_relative(self):
        raw = self.src.da.state_dict()
        net, _, report, _ = self.load(raw)
        self.assertEqual(report['new_numel'], net.coord_embed.weight.numel())
        self.assertEqual(net.coord_embed.weight.count_nonzero().item(), 0)
        self.assertFalse(net.da.pretrained.training)
        self.assertTrue(net.da.depth_head.training)
        self.assertFalse(any(p.requires_grad for p in net.da.pretrained.parameters()))
        self.assertTrue(all(p.requires_grad for p in net.da.depth_head.parameters()))
        with self.assertRaisesRegex(ValueError, 'relative'):
            self.load(raw, da_model_type='relative', mode='real')
        with self.assertRaisesRegex(ValueError, 'relative'):
            self.load(raw, da_model_type='relative', train_da='frozen')
        rel, arch, _, _ = self.load({'state_dict': raw}, da_model_type='relative')
        self.assertTrue(rel.calibration.bias.requires_grad)
        with torch.no_grad():
            rel.calibration.bias.fill_(.4)
        net, _, _, _ = self.load(dict(model=rel.state_dict(), config=arch), mode='sim')
        self.assertAlmostEqual(net.calibration.bias.item(), .4)

    def test_full_imports(self):
        layouts = [('tiles-gray-joint-v1', 'tiles.', 'joint'),
                   ('tiles-global-reference-v1', 'base.tiles.', 'joint'),
                   ('tiles-global-reference-v1', 'base.', 'tiles'),
                   ('reference-da-patches-v1', 'tiles.', 'reference_da')]
        for version, prefix, pipeline in layouts:
            with self.subTest(version=version, pipeline=pipeline):
                ck = dict(version=version, tiles_config=self.cfg, geometry=dict(pipeline=pipeline))
                state = {prefix+k: v for k, v in self.src.state_dict().items()}
                state['context.dummy'] = torch.ones(5)
                ck['joint' if version.startswith('tiles-gray') else 'model'] = state
                net, _, report, _ = self.load(ck, train_da='frozen', mode='both')
                self.assertFalse(net.training)
                self.assertEqual(report['trainable_numel'], 0)
                self.assertEqual(report['skipped_source_numel'], 5)
                self.assertEqual(report['skipped_source'], {'context.dummy': 5})
                self.assertTrue(report['reasons'])
                self.assertEqual(report['loaded_numel'], report['total_numel'])
                self.assertTrue(torch.equal(net.coord_embed.weight, self.src.coord_embed.weight))

    def test_old_phase_and_strict_loading(self):
        ck = dict(config=dict(self.cfg, spatial_mode='phase'), model=self.src.state_dict())
        for name in ('refiner', 'mask', 'phase_fusion'):
            ck['model'][name+'.weight'] = torch.zeros(3)
        net, _, report, _ = self.load(ck, train_da='all')
        self.assertEqual(report['skipped_source_numel'], 9)
        self.assertTrue(all(p.requires_grad for p in net.parameters()))
        self.assertIsNone(net.refiner)
        self.assertIsNone(net.mask)
        self.assertIsNone(net.phase_fusion)
        ck['model'].pop('coord_embed.weight')
        with self.assertRaisesRegex(RuntimeError, 'coord_embed'):
            self.load(ck)
        ck['model']['coord_embed.weight'] = torch.ones(3)
        with self.assertRaisesRegex(RuntimeError, 'size mismatch'):
            self.load(ck)

    def test_resume_and_transfer(self):
        arch = self.load(dict(config=self.cfg, model=self.src.state_dict()))[1]
        cfg = dict(self.cfg, grouped_sampling=True)
        ck = dict(version=VERSION, stage=1, model=self.src.state_dict(), arch=arch,
                  trainer=dict(epoch=3), geometry={k: cfg[k] for k in GEOMETRY})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'epoch3.pt'
            torch.save(ck, path)
            net, _, report, trainer = load_da(dict(cfg, checkpoint=path, resume=True), 'cpu')
        self.assertEqual(trainer, ck['trainer'])
        self.assertEqual(report['changes'], {})
        self.assertTrue(all(torch.equal(v, ck['model'][k]) for k, v in net.state_dict().items()))
        with self.assertRaisesRegex(ValueError, 'stage'):
            self.load(ck, stage=2, grouped_sampling=True, resume=True)
        with self.assertRaisesRegex(ValueError, 'grid_xy'):
            self.load(ck, grid_xy=[2, 3], grouped_sampling=True, resume=True)
        with self.assertRaisesRegex(ValueError, 'grouped_sampling'):
            self.load(ck, grouped_sampling=False, resume=True)
        _, _, report, state = self.load(ck, stage=2, grid_xy=[2, 3])
        self.assertEqual(report['changes']['grid_xy']['effective'], [2, 3])
        self.assertEqual(report['changes']['grouped_sampling'], dict(checkpoint=True, effective=False))
        self.assertEqual(state, {})

    def test_regular_v1_legacy_checkpoint(self):
        legacy = ('block_hw', 'grid_xy', 'decode_hw', 'decode_overlap_hw')
        ck = dict(version='block-phase-da-v1', stage=2, model=self.src.state_dict(),
                  arch=self.cfg, trainer=dict(epoch=4), geometry={k: self.cfg[k] for k in legacy})
        # Old caller and old file, both without the new settings.
        _, _, report, state = self.load(ck, stage=2, resume=True)
        self.assertEqual(state, ck['trainer'])
        self.assertEqual(report['changes'], {})
        # Switching the spatial permutation changes no DA tensors.
        net, _, report, state = self.load(ck, stage=2, grouped_sampling=True, random_local_decode=True,
                                          train_decode_windows=12)
        self.assertEqual(report['changes'], dict(grouped_sampling=dict(checkpoint=False, effective=True)))
        self.assertEqual(report['loaded_numel'], report['total_numel'])
        self.assertEqual(report['skipped_source_numel'], 0)
        self.assertTrue(all(torch.equal(v, ck['model'][k]) for k, v in net.state_dict().items()))
        self.assertEqual(state, {})
        self.assertNotIn('grouped_sampling', ck['geometry'])
        with self.assertRaisesRegex(ValueError, 'grouped_sampling'):
            self.load(ck, stage=2, grouped_sampling=True, resume=True)
        with self.assertRaisesRegex(ValueError, 'checkpoint.geometry.grouped_sampling'):
            self.load(dict(ck, geometry=dict(ck['geometry'], grouped_sampling='False')), stage=2)
        del ck['geometry']['block_hw']
        with self.assertRaisesRegex(ValueError, 'block_hw'):
            self.load(ck, stage=2)


if __name__ == '__main__':
    unittest.main()
