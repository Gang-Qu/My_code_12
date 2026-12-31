"""Real DA and TIFF I/O on synthetic small odd-sized sensor crops, no downloads."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import tifffile
import torch

from model import DepthModel
from reconstruct_real import sampling_rule
from settings import SETTINGS as BASE
from .run_block_phase import run


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cfg = dict(mode='train', device='cpu', epochs=1, train_da='decoder',
                        stage=1, compare_stages=True, train_decode_windows=2,
                        checkpoint=str(root/'base.pt'), output=str(root/'results'),
                        plots=False, block_hw=[28,28], grid_xy=[2,2],
                        decode_hw=[42,56], decode_overlap_hw=[14,14],
                        center_crop_hw=[60,82], train_save_every=1, train_eval_every=1,
                        real_every=1, real_black_dn=255., real_dn_per_unit=1024.,
                        real_save_npz=False, test_save_npz=False, preview_width=320)
        rng = np.random.default_rng(46)
        for name in ('train_y','train_depth','val_y','val_depth','real_dir'):
            (root/name).mkdir()
            self.cfg[name] = str(root/name)
            a = rng.random((68,96),dtype='f')
            if name.endswith('depth'):
                a = 2. + a
                a[8,10:14] = [0., np.nan, .1, 12.]
            if name=='real_dir':
                a = np.uint16(255.+1024.*a)
            tifffile.imwrite(root/name/'a.tiff', a, metadata=dict(sensor_hw=[136,164],origin_xy=[20,17]))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(64)
            arch = dict(BASE, encoder='vits', tile_hw=[42,56], overlap_hw=[14,14],
                        metric_max_depth=9., spatial_mode='tiles', depth_backend='da',
                        use_refiner=False, use_coordinate_prior=True)
            model = DepthModel(arch,load_pretrained=False)
            torch.save(dict(config=arch, rule=sampling_rule(arch), model=model.state_dict()), self.cfg['checkpoint'])

    def test_two_stages_and_resume(self):
        a = run(self.cfg)
        self.assertTrue((a/'best.pt').is_file())
        self.assertTrue((a/'train_metrics/epoch001/metrics.json').is_file())
        self.assertTrue(list((a/'train/epoch001').glob('*.png')))
        for sub in ('test/epoch001', 'real/epoch001'):
            self.assertTrue((a/sub/'stage_comparison.csv').is_file())
            self.assertTrue(list((a/sub).glob('*_stages.png')))
            self.assertTrue((a/sub/'stage2/metrics.json').is_file())
        m = json.loads((a/'test/epoch001/metrics.json').read_text())
        self.assertEqual(m['valid_pixels'],60*82-4)
        self.assertEqual(m['out_of_range']['above']['pixels'],1)
        self.assertEqual(m['out_of_range']['below']['pixels'],1)
        b = run(dict(self.cfg, checkpoint=str(a/'epoch001.pt'), stage=2, train_depth_policy='clip'))
        summary = json.loads((b/'history.jsonl').read_text())['train']
        self.assertEqual((summary['decoded_windows'], summary['total_windows']), (2, 4))
        self.assertEqual(summary['full_preview_replays'], 1)
        self.assertTrue(json.loads((b/'test/epoch001/metrics.json').read_text())['evaluation']['full_decode'])
        cfg = dict(self.cfg, checkpoint=str(b/'best.pt'), stage=2, train_depth_policy='clip')
        for key, changed in [('random_local_decode', False), ('train_decode_windows', 3)]:
            with self.assertRaisesRegex(ValueError,key):
                run(dict(cfg, epochs=2, resume=True, **{key:changed}))
        d = run(dict(cfg, epochs=2, resume=True, compare_stages=False))
        self.assertTrue((d/'epoch002.pt').is_file())
        self.assertFalse((d/'test/epoch002/stage_comparison.csv').exists())
        replay = run(dict(cfg, mode='both', checkpoint=str(d/'epoch002.pt'),
                          train_y='', train_depth='', test_save_npz=True, plots=True))
        self.assertTrue((replay/'test/stage1/metrics.json').is_file())
        self.assertTrue((replay/'test/depth_bins.png').is_file())
        self.assertTrue(list((replay/'test').glob('*.npz')))
        self.assertFalse(list((replay/'real').glob('*.npz')))
        for split in ('test','real'):
            tifs = list((replay/split).glob('*.tiff'))
            self.assertTrue(tifs)
            pred = tifffile.imread(tifs[0])
            self.assertEqual(pred.shape, (60,82))
            self.assertEqual(pred.dtype, np.float32)
        score = lambda p: json.loads(p.read_text())['mae_m']
        self.assertAlmostEqual(score(d/'test/epoch002/metrics.json'), score(replay/'test/metrics.json'))

    def test_check_and_bad_geometry(self):
        cfg = dict(self.cfg, mode='check', checkpoint='', train_y='', real_dir='')
        out = run(cfg)
        m = json.loads((out/'sampling/sim/sampling.json').read_text())
        self.assertEqual(m['origin_yx'], [20,26])
        self.assertTrue(m['pixel_roundtrip_exact'])
        with self.assertRaisesRegex(ValueError, 'block_hw'):
            run(dict(cfg,block_hw=[28,31]))
        with self.assertRaisesRegex(ValueError, 'decode_overlap_hw'):
            run(dict(cfg,decode_overlap_hw=[18,0]))
