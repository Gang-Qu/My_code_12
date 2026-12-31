"""Actual DA ViT-S on synthetic inputs. No external checkpoints or user data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest

import numpy as np
import tifffile
import torch

from model import DepthModel
from reconstruct_real import sampling_rule
from settings import SETTINGS as BASE
from tiles_region_joint.network import boxes
from .engine import VERSION as OLD_VERSION
from .reference_da import VERSION, PatchDA, configure, restore_da
from .run_reference import SETTINGS, run


class RandomDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(2)
        cls.arch = dict(BASE,spatial_mode='tiles',encoder='vits',metric_max_depth=20.,
                        depth_backend='da',use_coordinate_prior=True,use_refiner=True,
                        tile_hw=[42,56],overlap_hw=[12,14],checkpoint_da_activations=False)
        torch.manual_seed(88)
        cls.base = DepthModel(cls.arch,load_pretrained=False).eval()
        with torch.no_grad():
            cls.base.coord_embed.weight.normal_(std=.01)
        cls.cfg = dict(SETTINGS,device='cpu',pipeline='reference_da',reference_grid_hw=[2,2],
                       reference_patch_hw=[25,34],reference_inference_batch=3,da_patch_micro_batch=2,
                       train_tiles='frozen',reference_width=32)
        cls.origin = (9,16)
        cls.sensor = (140,200)
        cls.y = torch.rand(70,95)
        cls.ok = torch.ones_like(cls.y,dtype=torch.bool)
        cls.starts = [(0,0),(0,60),(42,0),(42,60)]

    def build(self,**options):
        c = dict(self.cfg,**options)
        configure(c)
        net = PatchDA(self.base,c)
        net.zero_grad(set_to_none=True)
        return net

    def local(self,net,starts=None,observed=None):
        return net.training_patches(self.y,self.ok if observed is None else observed,
                                    starts or self.starts,net.c['tile_hw'],self.origin,self.sensor)

    @torch.no_grad()
    def test_identity_with_nonzero_coordinates_and_padding(self):
        net = self.build().eval()
        origins = [(y+self.origin[0],x+self.origin[1]) for y,x in self.starts]
        raw = boxes(self.y,self.starts,net.c['tile_hw'])
        expected = torch.cat([self.base.forward_tiles(raw[i:i+2],origins[i:i+2],self.sensor)
                              for i in (0,2)])
        torch.testing.assert_close(self.local(net),expected,rtol=0,atol=0)
        for module in net.cross.values():
            module.gate.fill_(.5)
        net.c['use_references'] = False
        torch.testing.assert_close(self.local(net),expected,rtol=0,atol=0)
        net.c['use_references'] = True
        torch.testing.assert_close(self.local(net,observed=torch.zeros_like(self.ok)),expected)

    @torch.no_grad()
    def test_cross_chunk_influence_and_permutation(self):
        net = self.build().eval()
        for module in net.cross.values():
            module.gate.fill_(.4)
        original = self.local(net)
        order = [2,0,3,1]
        reordered = self.local(net,[self.starts[i] for i in order])
        torch.testing.assert_close(reordered,original[order],rtol=1e-5,atol=1e-5)
        # Change only the last block in microbatch 2. Block 0 can see it through K/V.
        changed = self.y.clone()
        changed[42:,60:] = 0.
        z = net.training_patches(changed,self.ok,self.starts,net.c['tile_hw'],self.origin,self.sensor)
        self.assertGreater((original[0]-z[0]).abs().max().item(),1.e-6)
        net.c['da_patch_micro_batch'] = 1
        torch.testing.assert_close(self.local(net),original,rtol=1e-5,atol=1e-5)
        a,_ = net.reconstruct(self.y,self.ok,self.origin,self.sensor,enabled=True)
        net.c['reference_inference_batch'] = 1
        b,_ = net.reconstruct(self.y,self.ok,self.origin,self.sensor,enabled=True)
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
        self.assertEqual(a.shape,self.y.shape)

    def test_gradient_paths_and_recompute(self):
        net = self.build(checkpoint_tiles=True)
        self.local(net).mean().backward()
        self.assertTrue(all(p.grad is None for p in net.tiles.parameters()))
        for module in net.cross.values():
            self.assertGreater(module.gate.grad.norm().item(),0.)
            with torch.no_grad():
                module.gate.fill_(.1)
        net.zero_grad(set_to_none=True)
        self.local(net).mean().backward()
        self.assertGreater(net.position[0].weight.grad.norm().item(),0.)
        grad = net.cross['3'].kv[1].weight.grad.clone()
        self.assertGreater(grad.norm().item(),0.)
        net.zero_grad(set_to_none=True)
        net.c['checkpoint_tiles'] = False
        self.local(net).mean().backward()
        torch.testing.assert_close(grad,net.cross['3'].kv[1].weight.grad)
        for mode in ('decoder','all'):
            net = self.build(train_tiles=mode,checkpoint_tiles=True)
            self.local(net).mean().backward()
            self.assertGreater(net.tiles.da.depth_head.scratch.output_conv2[2].weight.grad.norm().item(),0.)
            projection = net.tiles.da.pretrained.patch_embed.proj
            self.assertEqual(projection.weight.grad is not None,mode=='all')

    def test_import_official_and_prior_scheme(self):
        cfg = dict(self.cfg,encoder='vits',da_model_type='metric',metric_max_depth=20.)
        model,_,report = restore_da(cfg,Path('official.pth'),self.base.da.state_dict(),
                                    reference_version=OLD_VERSION)
        self.assertEqual(report['loaded_numel'],sum(p.numel() for p in self.base.da.parameters()))
        torch.testing.assert_close(model.tiles.da.pretrained.cls_token,self.base.da.pretrained.cls_token)
        torch.testing.assert_close(model.tiles.da.depth_head.projects[2].weight,
                                   self.base.da.depth_head.projects[2].weight)
        old = {'base.tiles.'+k:v for k,v in self.base.state_dict().items()}
        old['encoder.example'] = torch.ones(20)
        ck = dict(version=OLD_VERSION,geometry={'pipeline':'joint'},tiles_config=self.arch,model=old)
        _,_,report = restore_da(dict(self.cfg),Path('e.pt'),ck,reference_version=OLD_VERSION)
        self.assertEqual(report['skipped_source_numel'],20)
        self.assertEqual(report['loaded_numel'],sum(p.numel() for p in self.base.parameters()))
        with self.assertRaisesRegex(ValueError,'da_context_levels'):
            self.build(da_context_levels=[0,3])

    def test_train_resume_and_both(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ck = root/'original.pt'
            torch.save(dict(config=self.arch,model=self.base.state_dict(),rule=sampling_rule(self.arch)),ck)
            cfg = dict(self.cfg,checkpoint=str(ck),epochs=1,output=str(root/'out'),
                       plots=False,test_save_npz=False,real_save_npz=False,train_save_every=1,
                       train_batches_per_frame=2,real_every=1,compare_without_references=True)
            rng = np.random.default_rng(77)
            for key in ('train_y','train_depth','val_y','val_depth','real_dir'):
                d = root/key
                d.mkdir()
                a = rng.random((35,52),dtype=np.float32)
                if key.endswith('depth'):
                    a += 2.
                tifffile.imwrite(d/'image.tiff',a)
                cfg[key] = str(d)
            with patch('tiles_global_reference.network.PatchEncoder',side_effect=AssertionError('CNN')):
                first = run(cfg)
            continuous = run(dict(cfg,epochs=2,real_every=0,train_save_every=0,compare_without_references=False))
            ck.unlink()
            stats = json.loads((first/'history.jsonl').read_text())['train']
            self.assertEqual((stats['max_large_windows'],stats['min_small_patches']),(0,4))
            self.assertGreater(stats['gate_mean_abs']['2'],0.)
            self.assertTrue((first/'test/epoch001/reference_comparison.csv').exists())
            self.assertTrue(list((first/'train/epoch001').glob('*.png')))
            resume = dict(cfg,checkpoint=str(first/'epoch001.pt'),pipeline='auto',epochs=2,resume=True)
            second = run(resume)
            path = second/'epoch002.pt'
            state = torch.load(path,map_location='cpu',weights_only=True)
            self.assertEqual(state['version'],VERSION)
            self.assertEqual(state['trainer']['epoch'],2)
            other = torch.load(continuous/'epoch002.pt',map_location='cpu',weights_only=True)
            for key,val in state['model'].items():
                torch.testing.assert_close(val,other['model'][key],atol=0,rtol=0)
            self.assertEqual(state['trainer']['scheduler'],other['trainer']['scheduler'])
            self.assertTrue(torch.equal(state['trainer']['cpu_rng'],other['trainer']['cpu_rng']))
            for param,values in state['trainer']['optimizer']['state'].items():
                for key,val in values.items():
                    torch.testing.assert_close(val,other['trainer']['optimizer']['state'][param][key],
                                               atol=0,rtol=0)
            del other,state
            replay = run(dict(resume,checkpoint=str(path),mode='both',resume=False))
            report = json.loads((replay/'weight_load.json').read_text(encoding='utf8'))
            self.assertEqual(report['total_numel'],report['loaded_numel'])
            for split in ('test','real'):
                def read(folder):
                    return tifffile.imread(next(folder.glob('*_depth_m.tiff')))
                np.testing.assert_array_equal(read(second/split/'epoch002'),read(replay/split))
