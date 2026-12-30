"""CPU integration: frozen DA training, reload, paired inference and optional Global Basis."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import tifffile
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from model import DepthModel
from outputs import read_test_panels
from reconstruct_real import sampling_rule
from settings import SETTINGS as BASE
from tiles_region_joint.physics import _import_basis
from tiles_region_joint.run_tiles import run, SETTINGS

BASIS = Path(os.environ.get('GLOBAL_BASIS_ROOT', ROOT.parent/'My_code_11'/'psf_global_basis')).resolve()


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(2)
        weight_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(weight_dir.cleanup)
        cls.tiles = Path(weight_dir.name)/'tiles.pt'
        # Keep the random DA output around 4.5 m so the optical gradient is not clipped.
        cfg = dict(BASE, spatial_mode='tiles',depth_backend='da',encoder='vits',device='cpu',
                   da_model_type='metric',metric_max_depth=9.,depth_min=.6,depth_max=9.,
                   use_refiner=False,use_coordinate_prior=True,use_global_depth=False,
                   tile_hw=[48,64],overlap_hw=[16,22],tile_bias_strength=0.)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(725)
            net = DepthModel(cfg,load_pretrained=False).eval()
            torch.save(dict(config=cfg,model=net.state_dict(),rule=sampling_rule(cfg)),cls.tiles)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        keys = ('train_y','train_depth','val_y','val_depth','real_dir')
        self.paths = {name:self.root/name for name in keys}
        for folder in self.paths.values():
            folder.mkdir()
        self.cfg = dict(SETTINGS,mode='train',device='cpu',precision='float32',
                        output=str(self.root/'runs'),epochs=1,save_depth_tiff=True,
                        preview_width=306,plots=False,train_tiles='frozen',layout='quad',
                        train_batches_per_frame=1,tiles_checkpoint=str(self.tiles),joint_checkpoint='',
                        train_y=str(self.paths['train_y']),train_depth=str(self.paths['train_depth']),
                        val_y=str(self.paths['val_y']),val_depth=str(self.paths['val_depth']),
                        real_dir=str(self.paths['real_dir']), real_black_dn=250.,real_dn_per_unit=1024.,
                        real_camera_profile='',sim_camera_profile='',sensor_hw=None,
                        center_crop_hw=[68,102],depth_scale=1.,depth_min=.6,depth_max=9.,
                        tile_hw=[48,64],overlap_hw=[16,22],resume=False,
                        w_physics=0.,basis_root='',basis_checkpoint='',clean_dir='')
        self.sensor = [132,172]
        self.origin = [23,19]
        self.shape = (74,109)
        self.tags = dict(sensor_hw=self.sensor,origin_xy=self.origin)
        gen = np.random.default_rng(275)
        self.source = gen.random(self.shape,dtype=np.float32)
        self.depth = 2.+.6*(np.indices(self.shape)[1]>=54).astype('f')
        linear = gen.integers(1,1024,self.shape,dtype=np.uint16)
        self._store('val_y',linear.astype('f')/1024)
        self._store('real_dir',linear+250,units=None)
        self._store('val_depth',self.depth,units='m')
        self._store('train_y',self.source)
        self._store('train_depth',self.depth,units='m')

    def _store(self,folder,values,units='linear',**options):
        name = 'training' if folder.startswith('train') else 'scene'
        meta = dict(self.tags,**options)
        if units is not None:
            meta['units'] = units
        tifffile.imwrite(self.paths[folder]/(name+'.tiff'),values,metadata=meta)

    def _train_once(self,c):
        out = run(c)
        self.assertTrue((out/'best.pt').is_file())
        self.assertTrue((out/'epoch_001.pt').is_file())
        rows = (out/'history.jsonl').read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(rows),1)
        history = json.loads(rows[0])
        self.assertEqual(history['updates'],c['train_batches_per_frame'])
        return out,history

    def _both(self,best):
        # Deliberately supply neither a source DA checkpoint nor the optical model.
        out = run(dict(self.cfg,mode='both',tiles_checkpoint='',joint_checkpoint=str(best),
                       train_y='',train_depth='',clean_dir='',basis_checkpoint='',basis_root=''))
        grids = []
        for split in ('sim','real'):
            directory = out/split
            scores = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(set(scores),set('ABCDE'))
            self.assertEqual('mae_m' in scores['E'],split=='sim')
            z = tifffile.imread(directory/'frames'/'scene'/'E_depth_m.tiff')
            self.assertEqual(z.shape,tuple(self.cfg['center_crop_hw']))
            self.assertEqual(z.dtype,np.float32)
            self.assertTrue(np.isfinite(z).all())
            grids.append(z)
        # Exact binary linear intensities correspond to the integer DN scene.
        np.testing.assert_allclose(*grids,atol=2e-5,rtol=2e-6)

    def test_flat_corrected_camera_matches_linear_simulation(self):
        dark = self.paths['real_dir']/'dark.tiff'
        white = self.paths['real_dir']/'white.tiff'
        tifffile.imwrite(dark,np.full(self.sensor,250,np.uint16))
        tifffile.imwrite(white,np.full(self.sensor,250+1024,np.uint16))
        self.cfg.update(real_flat_correction=True,real_dark_tiff=str(dark),real_flat_tiff=str(white),
                        real_black_dn=None,real_dn_per_unit=None)
        out,_ = self._train_once(self.cfg)
        self._both(out/'best.pt')

    def test_ordinary_training_resume_and_deployment(self):
        out,record = self._train_once(self.cfg)
        self.assertEqual(record['physics_rois'],0)
        self.assertEqual(record['preview_frames'],1)
        self._both(out/'best.pt')
        resumed = run(dict(self.cfg,resume=True,epochs=2,joint_checkpoint=str(out/'epoch_001.pt')))
        self.assertTrue((resumed/'epoch_002.pt').is_file())
        self.assertFalse((resumed/'epoch_001.pt').exists())
        self.assertTrue((resumed/'train/epoch002/epoch002_iter000001_training.png').is_file())

    def test_full_frame_pngs_and_epoch_local_steps(self):
        # Match the training and validation sources so the final preview must equal the E panel.
        for split in ('train_y','val_y'):
            self._store(split,self.source)
        for key in ('val_y','val_depth'):
            directory = self.paths[key]
            (directory/'second.tiff').write_bytes((directory/'scene.tiff').read_bytes())
        cfg = dict(self.cfg,epochs=2,train_save_every=3,train_batches_per_frame=3,real_every=1)
        out = run(cfg)
        for epoch in (1,2):
            label = f'epoch{epoch:03d}'
            train = out/'train'/label
            test = out/'test'/label
            logs = [json.loads(line) for line in (train/'previews.jsonl').read_text().splitlines()]
            self.assertEqual([s['step'] for s in logs],[1,3])
            self.assertEqual(sorted(p.name for p in train.glob('*.png')),[s['preview'] for s in logs])
            self.assertEqual([p for p in train.iterdir() if p.suffix in ('.npz','.tiff')],[])
            full = train/f'{label}_iter000003_training.png'
            gt,pred = read_test_panels(full)
            self.assertEqual(gt.shape,(*cfg['center_crop_hw'],3))
            self.assertEqual(pred.shape,gt.shape)
            self.assertEqual(sorted(p.name for p in test.glob('*.png')),['0000_scene.png','0001_second.png'])
            np.testing.assert_array_equal(pred,read_test_panels(test/'0000_scene.png')[1])
            folder = out/f'epoch_{epoch:03d}'
            for name in ('scene','second'):
                d = folder/'sim'/'frames'/name
                for file in ('comparison.png','error.png','E_depth_m.tiff'):
                    self.assertTrue((d/file).is_file())
            self.assertTrue((folder/'real/frames/scene/comparison.png').is_file())
        with self.assertRaisesRegex(ValueError,'train_save_every'):
            run(dict(cfg,train_save_every=-1))

    def test_disabling_previews_preserves_updates(self):
        cfg = dict(self.cfg,train_batches_per_frame=2)
        a,enabled = self._train_once(dict(cfg,train_save_every=1))
        b,disabled = self._train_once(dict(cfg,train_save_every=0))
        self.assertFalse((b/'train').exists())
        self.assertEqual((enabled['preview_frames'],disabled['preview_frames']),(2,0))
        self.assertEqual(enabled['train'],disabled['train'])
        def weights(path):
            return torch.load(path/'best.pt',map_location='cpu',weights_only=True)['joint']
        before,after = weights(a),weights(b)
        for key in before:
            self.assertTrue(torch.equal(before[key],after[key]),key)

    @unittest.skipUnless((BASIS/'run_basis.py').is_file(),'Set GLOBAL_BASIS_ROOT to psf_global_basis')
    def test_global_basis_closure_and_training(self):
        basis,projector = _import_basis(BASIS)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(608)
            field = basis.GlobalBasisField((4,6),4,(4,4,5),'dense')
            with torch.no_grad():
                field.coefficients.weight.normal_(std=3.)
        path = self.root/'basis.pt'
        ck = dict(kernel_hw=field.kernel_hw,sensor_hw=self.sensor,depth_range_m=(.6,9.),
                  field_variant=field.variant,basis_rank=field.rank,anchors_xyz=field.anchors_xyz,
                  coordinate_mode=field.coordinate_mode,development_sha256=[],state_dict=field.state_dict())
        torch.save(ck,path)
        tags = dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    scene_output_format='float32',scene_depth_step_m=0.,scene_block_hw=[1,1],
                    sensor_hw=self.sensor,kernel_hw=list(field.kernel_hw),scene_origin_xy=self.origin,
                    depth_range_m=[.6,9.])
        op = projector(field,ck,self.shape,self.origin,'cpu',tile_pixels=256)
        signal = op.forward(torch.from_numpy(self.source),torch.from_numpy(self.depth)).numpy()
        self._store('train_y',signal,optical_config_v1=tags)
        clear = self.root/'clear'
        clear.mkdir()
        tifffile.imwrite(clear/'training.tiff',self.source,metadata=dict(self.tags,units='linear'))
        c = dict(self.cfg,basis_root=str(BASIS),basis_checkpoint=str(path),clean_dir=str(clear),
                 clean_mode='aligned',w_physics=.1,physics_every=1,physics_roi_hw=[9,13],
                 physics_rois=2,physics_check_mae=2e-6,physics_block_hw=[1,1],physics_tile_pixels=64)
        check = dict(c,mode='physics_check',tiles_checkpoint='')
        rows = json.loads((run(check)/'physics_check.json').read_text(encoding='utf-8'))
        self.assertEqual(len(rows),1)
        self.assertGreater(rows[0]['rois'],0)
        self.assertLess(rows[0]['gt_mae'],c['physics_check_mae'])
        for key in ('probe_minus_mae','probe_plus_mae'):
            self.assertGreater(rows[0][key],rows[0]['gt_mae'])
        out,record = self._train_once(c)
        self.assertGreater(record['physics_rois'],0)
        trace = json.loads((out/'physics.jsonl').read_text(encoding='utf-8').splitlines()[0])
        self.assertLess(trace['clipped_fraction'],1.)
        self.assertGreater(trace['pred_mae'],trace['gt_mae'])
        self._both(out/'best.pt')
        self._store('train_y',signal+.05,optical_config_v1=tags)
        with self.assertRaisesRegex(ValueError,'closure MAE'):
            run(check)


if __name__=='__main__':
    unittest.main()
