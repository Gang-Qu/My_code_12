"""Synthetic CPU replay against the normal reconstruction path, without data files."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

if __package__:
    from .adapter import load_predictor
else:
    from adapter import load_predictor

import sampling
from model import DepthModel
from reconstruct_real import reconstruct, sampling_rule
from settings import SETTINGS


class ProbeAdapterTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        torch.manual_seed(22)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ck = self.root / 'epoch_003.pt'
        self.report = self.root / 'reports' / 'load.json'
        self.c = dict(SETTINGS, device='cpu', depth_backend='psf_lite', psf_lite_width=4,
                      inference_batch_size=2, spatial_mode='phase', phase_grid_xy=[3, 2],
                      phase_mask_seed=93, use_coordinate_prior=True, report_tile_consistency=False)
        self.y = 2 * np.random.default_rng(5).random((43, 67), dtype=np.float32)
        self.meta = dict(sensor_origin_yx=(15, 7), sensor_hw=(91, 133))

    def replay(self, c):
        source = DepthModel(c, load_pretrained=False).eval()
        with torch.no_grad():
            source.coord_embed.weight.uniform_(-0.05, 0.05)
            if source.phase_fusion is not None:
                source.phase_fusion.correct[-1].bias.fill_(.125)
            if source.mask is not None:
                for p in source.mask.parameters():
                    p.uniform_(-1, 1)
        torch.save(dict(model=source.state_dict(), config=c, rule=sampling_rule(c)), self.ck)
        with patch.object(sampling, 'MASK_DIR', self.root / 'base'):
            expected = reconstruct(source, self.y, c, 'cpu', meta=dict(self.meta))
        with patch.object(sampling, 'MASK_DIR', self.root / 'unrelated'):
            predict = load_predictor(self.ck, 'cpu', dict(inference_batch_size=2), self.report)
            result = predict(self.y, *self.meta.values())
            self.assertEqual(sampling.MASK_DIR, self.root/'unrelated')
            self.assertFalse(sampling.MASK_DIR.exists())
        report = json.loads(self.report.read_text(encoding='utf8'))
        self.assertEqual(report['loaded_numel'], sum(p.numel() for p in source.parameters()))
        self.assertEqual(report['skipped_numel'], 0)
        self.assertTrue(report['strict_inference_weights'])
        self.assertEqual(result['final'].dtype, np.float32)
        np.testing.assert_allclose(result['final'], expected, atol=1e-6, rtol=1e-6)
        if source.phase_fusion is not None:
            np.testing.assert_allclose(result['coarse'], expected - .125, atol=1e-6)
        else:
            self.assertEqual(set(result), {'final'})
        return predict

    def test_tiles_and_validation(self):
        predict = self.replay(dict(self.c, spatial_mode='tiles', tile_hw=[30, 35], overlap_hw=[4, 5],
                                   sensor_hw=list(self.meta['sensor_hw'])))
        with self.assertRaisesRegex(ValueError, 'sensor_hw'):
            predict(self.y, (1, 2), self.y.shape)
        with self.assertRaisesRegex(ValueError, 'checkpoint sensor_hw'):
            predict(self.y, (1, 2), (400, 600))
        with self.assertRaisesRegex(ValueError, 'float32'):
            predict(self.y.astype(np.uint16), *self.meta.values())
        with self.assertRaisesRegex(ValueError, 'finite'):
            predict(self.y * np.nan, *self.meta.values())

    def test_legacy_phase_and_learned(self):
        legacy = dict(self.c)
        for key in ('phase_grid_xy', 'phase_arch', 'spatial_mode'):
            del legacy[key]
        self.replay(legacy)
        self.assertTrue((self.report.parent/'probe_masks'/'fixed_seed93_v1.npz').is_file())
        self.replay(dict(self.c, phase_mask_mode='learned', mask_tile_hw=[2, 4]))

    def test_phase_fusion_coarse_and_final(self):
        self.replay(dict(self.c, phase_arch='fusion', depth_backend='da', encoder='vits'))

    def test_no_partial_weights_or_fallback(self):
        with self.assertRaises(FileNotFoundError):
            load_predictor('', 'cpu', {}, self.report)
        torch.save(dict(config=self.c, model={}, rule=sampling_rule(self.c)), self.ck)
        with self.assertRaisesRegex(RuntimeError, 'Missing key'):
            load_predictor(self.ck, 'cpu', {}, self.report)
        self.assertFalse(self.report.exists())


if __name__ == '__main__':
    unittest.main()
