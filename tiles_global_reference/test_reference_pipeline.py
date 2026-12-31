"""CPU end-to-end regression on tiny native TIFFs. Uses no private measurements."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile
import torch

from model import DepthModel
from reconstruct_real import sampling_rule
from settings import SETTINGS as BASE
from tiles_region_joint.run_tiles import SETTINGS as GRAY
from .frames import read_frame
from .run_reference import run, SETTINGS


class Integration(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cfg = dict(device='cpu',epochs=1,train_tiles='frozen',checkpoint=str(root/'base.pt'),
                        output=str(root/'output'),plots=False,train_batches_per_frame=2,
                        reference_grid_hw=[2,3],reference_patch_hw=[20,20],reference_width=32,
                        center_crop_hw=[60,82],train_save_every=2,train_eval_every=1,
                        real_every=1,real_black_dn=255.,real_dn_per_unit=1024.,
                        real_save_npz=False,test_save_npz=False,preview_width=320)
        gen = np.random.default_rng(42)
        tags = dict(sensor_hw=[136,164],origin_xy=[20,17])
        for name in ('train_y','train_depth','val_y','val_depth','real_dir'):
            (root/name).mkdir()
            self.cfg[name] = str(root/name)
            a = gen.random((68,96),dtype='f')
            if name.endswith('depth'):
                a = 2. + a
                a[8,10:14] = [0.,np.nan,.1,12.]
            if name=='real_dir':
                a = np.uint16(255.+1024.*a)
            tifffile.imwrite(root/name/'a.tiff',a,metadata=tags)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(612)
            arch = dict(BASE,encoder='vits',tile_hw=[42,56],overlap_hw=[14,14],
                        metric_max_depth=9.,spatial_mode='tiles',depth_backend='da',use_coordinate_prior=True)
            model = DepthModel(arch,load_pretrained=False)
            torch.save(dict(config=arch,rule=sampling_rule(arch),model=model.state_dict()),self.cfg['checkpoint'])

    def test_resume_real_and_sim(self):
        self.cfg.update(tile_accum_steps=2,checkpoint_tiles=True,train_depth_policy='clip')
        folder = run(self.cfg)
        self.assertTrue((folder/'best.pt').is_file())
        self.assertEqual(len(list((folder/'train'/'epoch001').glob('*.png'))),2)
        self.assertTrue((folder/'train_metrics'/'epoch001'/'metrics.json').is_file())
        metrics = json.loads((folder/'test'/'epoch001'/'metrics.json').read_text())
        self.assertEqual(metrics['valid_pixels'],60*82-4)
        self.assertEqual(metrics['out_of_range']['above']['pixels'],1)
        self.assertEqual(metrics['out_of_range']['below']['pixels'],1)
        history = json.loads((folder/'history.jsonl').read_text())
        self.assertGreater(sum(history['train']['gate_mean_abs'].values()),0)
        Path(self.cfg['checkpoint']).unlink()  # A trained reference checkpoint is self-contained.
        cfg = dict(self.cfg,checkpoint=str(folder/'epoch001.pt'),resume=True,epochs=2)
        resumed = run(cfg)
        trained = resumed/'epoch002.pt'
        self.assertTrue(trained.is_file())
        replay = run(dict(self.cfg,mode='both',checkpoint=str(trained),
                          train_y='',train_depth='',compare_without_references=True))
        for split in ('test','real'):
            a,b = resumed/split/'epoch002',replay/split
            self.assertTrue((b/'without_references'/'metrics.json').is_file())
            self.assertTrue((b/'reference_comparison.csv').is_file())
            self.assertFalse(list(b.glob('*.npz')))
            def depth(d):
                return tifffile.imread(next(d.glob('*_depth_m.tiff')))
            self.assertEqual(depth(a).shape,(60,82))
            np.testing.assert_array_equal(depth(a),depth(b))
        report = json.loads((replay/'weight_load.json').read_text('utf8'))
        self.assertEqual(report['loaded_numel'],report['total_numel'])

    def test_train_joint_and_local_overview(self):
        for kind in ('tiles','joint'):
            with self.subTest(pipeline=kind):
                folder = run(dict(self.cfg,train_tiles='decoder',pipeline=kind,use_global_depth=kind=='tiles',
                                  train_batches_per_frame=1,real_every=0,train_eval_every=0,
                                  global_max_side=42,w_region=.1,test_save_npz=True))
                test = folder/'test'/'epoch001'
                self.assertTrue(list(test.glob('*.npz')))
                self.assertEqual((test/'joint_controls').is_dir(),kind=='joint')
                hist = json.loads((folder/'history.jsonl').read_text())
                self.assertGreater(hist['train']['overview'],0.)

    def test_no_depth_label_in_reference_mask(self):
        c = {**BASE,**GRAY,**SETTINGS,**self.cfg,'train_depth_policy':'clip'}
        pair = tuple(Path(c[k])/'a.tiff' for k in ('train_y','train_depth'))
        a,b = read_frame(c,'train',pair,optimize=True),read_frame(c,'train',pair)
        np.testing.assert_array_equal(a['measurement_valid'],b['measurement_valid'])
        self.assertTrue(a['measurement_valid'].all())
        self.assertEqual(a['coverage_percent'],b['coverage_percent'])
        self.assertEqual(int(a['valid'].sum()-b['valid'].sum()),2)
        np.testing.assert_allclose(a['gt'][4,3:7],[0.,0.,.6,9.])
        self.assertEqual(a['origin_yx'],(20,26))
