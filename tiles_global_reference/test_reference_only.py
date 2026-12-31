"""CPU checks for single-branch reconstruction and checkpoint isolation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
import torch

from . import engine
from .network import PatchEncoder
from .reference_only import VERSION, field_starts
from .run_reference import run, SETTINGS


class SmallBlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.c = dict(SETTINGS,device='cpu',pipeline='reference_only',checkpoint='',
                      output=str(self.root/'out'),reference_grid_hw=[2,3],reference_patch_hw=[17,19],
                      reference_inference_batch=5,reference_width=32,precision='float32',
                      epochs=1,train_prefetch=False,plots=False,real_every=1,train_save_every=1,
                      real_black_dn=250.,real_dn_per_unit=1000.,test_save_npz=False,real_save_npz=False)

    def test_starts_and_pixel_geometry(self):
        c = dict(self.c,reference_grid_hw=[8,16],reference_patch_hw=[112,112])
        starts = field_starts((3672,5496),c,123)
        self.assertEqual(len(set(starts)),128)
        self.assertEqual(starts,field_starts((3672,5496),c,123))
        self.assertNotEqual(starts,field_starts((3672,5496),c,124))
        self.assertEqual(field_starts((19,31),c),[(0,0)])
        net,*_ = engine.restore(self.c,'cpu')
        y = torch.arange(750,dtype=torch.float32).reshape(25,30)
        ok = torch.ones_like(y,dtype=torch.bool)
        ok[2,3] = False
        x,xy = net._inputs(y,ok,[(2,3)],(17,19),(10,30),(70,100))
        torch.testing.assert_close(x[0,:,0,0],torch.zeros(2))
        torch.testing.assert_close(x[0,0,1:,1:],y[3:19,4:22])
        torch.testing.assert_close(xy[0],2*torch.tensor([20/69,42/99])-1)

    def test_gradients_and_fusion(self):
        torch.manual_seed(14)
        self.c['checkpoint_tiles'] = True
        net,*_ = engine.restore(self.c,'cpu')
        self.assertFalse(hasattr(net,'tiles'))
        y = torch.rand(42,52)
        ok = torch.ones_like(y,dtype=torch.bool)
        args = y,ok,field_starts(y.shape,self.c,42),(17,19),(5,6),(70,80)
        z = net.training_patches(*args)
        self.assertEqual(z.shape,(6,17,19))
        z.mean().backward()
        for p in (net.encoder.spatial[0].weight,net.context.query[1].weight,net.head[-1].weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm().item(),0.)
        net.eval()
        a = net.reconstruct(y,ok,(5,6),(70,80))[0]
        self.c['reference_inference_batch'] = 1
        b = net.reconstruct(y,ok,(5,6),(70,80))[0]
        torch.testing.assert_close(a,b,atol=1.e-5,rtol=1.e-5)
        # Identity depth patches must reconstruct all pixels, including non-divisible edges.
        with patch.object(net,'forward',side_effect=lambda x,xy,bank:x[:,0]):
            for h,w in ((42,52),(8,51),(10,11)):
                out,_ = net.reconstruct(y[:h,:w],ok[:h,:w],(5,6),(70,80))
                torch.testing.assert_close(out,y[:h,:w])

    def test_encoder_transfer_and_bad_inputs(self):
        enc = PatchEncoder(96)
        path = self.root/'transfer.pt'
        weights = {'encoder.'+k:v for k,v in enc.state_dict().items()}
        weights['base.da.dummy'] = torch.rand(120)
        torch.save(dict(version=engine.VERSION,model=weights),path)
        cfg = dict(self.c,checkpoint=str(path))
        net,_,report,_ = engine.restore(cfg,'cpu')
        self.assertEqual(report['loaded_numel'],sum(p.numel() for p in enc.parameters()))
        self.assertEqual(report['skipped_source_numel'],120)
        torch.testing.assert_close(net.encoder.token[0].weight,enc.token[0].weight)
        with self.assertRaisesRegex(ValueError,'trained reference_only'):
            engine.restore(dict(cfg,mode='real'),'cpu')
        with self.assertRaisesRegex(ValueError,'compare_without_references'):
            engine.restore(dict(self.c,compare_without_references=True),'cpu')
        torch.save({'model':weights},path)
        with self.assertRaisesRegex(ValueError,'No patch encoder'):
            engine.restore(cfg,'cpu')

    def test_training_resume_and_standalone_inference(self):
        rng = np.random.default_rng(42)
        for k in ('train_y','train_depth','val_y','val_depth','real_dir'):
            d = self.root/k
            d.mkdir()
            self.c[k] = str(d)
            a = rng.random((41,57),dtype='f')
            if k.endswith('depth'):
                a += 2.
                a[4,6] = np.nan
            if k=='real_dir':
                a = (a*1000+250).astype(np.uint16)
            tifffile.imwrite(d/'example.tiff',a)
        with patch('tiles_global_reference.weights.DepthModel',side_effect=AssertionError('Built DA')):
            first = run(self.c)
            trained = run(dict(self.c,epochs=2))
            cont = run(dict(self.c,epochs=2,resume=True,checkpoint=str(first/'epoch001.pt')))
            a,b = [torch.load(d/'epoch002.pt',map_location='cpu',weights_only=True) for d in (trained,cont)]
            self.assertEqual(a['version'],VERSION)
            for key,value in a['model'].items():
                torch.testing.assert_close(value,b['model'][key],atol=0,rtol=0)
            self.assertEqual(a['trainer']['scheduler'],b['trainer']['scheduler'])
            self.assertTrue(torch.equal(a['trainer']['cpu_rng'],b['trainer']['cpu_rng']))
            self.assertTrue(list((first/'train'/'epoch001').glob('*.png')))
            history = json.loads((first/'history.jsonl').read_text())['train']
            self.assertEqual((history['max_large_windows'],history['min_small_patches']),(0,6))
            deployed = run(dict(self.c,pipeline='auto',mode='both',checkpoint=str(cont/'epoch002.pt')))
            for key in ('test','real'):
                def image(folder):
                    return tifffile.imread(next(folder.glob('*_depth_m.tiff')))
                np.testing.assert_array_equal(image(cont/key/'epoch002'),image(deployed/key))
