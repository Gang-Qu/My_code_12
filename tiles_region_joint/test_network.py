"""Geometry, window solve and DA feature flow tests with tiny native CPU inputs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from model import DepthModel
from settings import SETTINGS
from tile_inference import tile_plan, tiled_predict
from tiles_region_joint.network import (GrayTiles, WindowGraph, _aligned, _lift,
                                        lattice, predict, supervision, training_groups)


def config(**kwargs):
    c = dict(SETTINGS, encoder='vits', depth_backend='da', device='cpu', spatial_mode='tiles',
             use_refiner=False, use_coordinate_prior=True, use_global_depth=False,
             tile_bias_strength=0., tile_hw=[27,36], overlap_hw=[8,12],
             train_tiles='frozen', layout='quad', graph_strength=2.,
             precision='float32', cell_px=8, cell_min_valid=.5, target_coverage=.95,
             edge_gap_m=.10, edge_positive_weight=4., hops=[1,2,4,1],
             tile_micro_batch=1, inference_batch_size=3)
    c.update(kwargs)
    return c


class Graph(unittest.TestCase):
    def test_training_layout(self):
        valid = np.ones((75,99),bool)
        for layout, count in (('pair',2),('quad',4)):
            c = config(layout=layout, train_batches_per_frame=5)
            groups = list(training_groups(valid,c,2,1))
            self.assertEqual(groups,list(training_groups(valid,c,2,1)))
            self.assertEqual(len(groups),5)
            for starts, edges in groups:
                self.assertEqual(len(starts),count)
                self.assertEqual(len(edges),4 if count==4 else 1)
                self.assertEqual(len(set(starts)),count)
                for y,x in starts:
                    self.assertTrue(0<=y<=75-27 and 0<=x<=99-36)
                for i,j in edges:
                    dy,dx = np.subtract(starts[j],starts[i])
                    self.assertTrue(0<=dy<27 and 0<=dx<36 and ((dy==0) != (dx==0)))
                if count==4:
                    self.assertEqual(set(edges),{(0,1),(0,2),(1,3),(2,3)})
        single = next(training_groups(valid[:20,:30],config(),1,0))
        self.assertEqual(single,([(0,0)],[]))
        starts, edges = next(training_groups(valid[:25],config(),1,0))
        self.assertEqual((len(starts),len(edges)),(2,1))
        self.assertFalse(list(training_groups(~valid,config(),1,0)))

    def test_sign_scale_and_invalid_overlap(self):
        graph = WindowGraph()
        for p in graph.parameters():
            torch.nn.init.zeros_(p)
        # mean(z0-z1)=+1. Correcting a positive bias requires a negative shift.
        strength = 2.
        weight = strength*np.log(2.)
        expected = weight/(1.+2.*weight)
        for step in ((0,3),(2,0)):
            z = torch.ones((2,4,5))*torch.tensor([4.,3.])[:,None,None]
            z.requires_grad_()
            ok = torch.ones_like(z,dtype=torch.bool)
            starts, edges = [(0,0),step],[(0,1)]
            b = graph(z,ok,starts,edges,strength)
            torch.testing.assert_close(b,torch.tensor([-expected,expected],dtype=z.dtype))
            b[0].backward()
            self.assertAlmostEqual(z.grad[0].sum().item(),-expected,places=6)
            self.assertAlmostEqual(z.grad[1].sum().item(),expected,places=6)
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertFalse(graph(z.detach()+3.,ok,starts,edges,0.).any())
            torch.testing.assert_close(graph(z.detach()+3.,ok,starts,edges,strength),b.detach())
            ok[1] = False
            self.assertFalse(graph(z,ok,starts,edges,strength).any())
            self.assertFalse(graph(z,ok,starts,[],strength).any())

    def test_aligned_short_final_cells(self):
        # Sensor pixels 0..36 and 0..64 with a 5-pixel and a 1-pixel final cell.
        y = torch.tensor([3.5,11.5,19.5,27.5,34.])
        x = torch.tensor([3.5,11.5,19.5,27.5,35.5,43.5,51.5,59.5,64.])
        field = (y[:,None]+2*x[None,:])[None,None]
        z = _lift(field,(37,65),8)[0]
        expected = (torch.arange(37).clamp(3.5,34.)[:,None]+2*torch.arange(65).clamp(3.5,64.)[None,:])
        torch.testing.assert_close(z,expected)
        starts = [(0,0),(10,29)]
        out = _aligned(field,starts,(27,36),(37,65),8)
        for k,(i,j) in enumerate(starts):
            yy = (torch.tensor([3.5,11.5,19.5,25.])+i).clamp(3.5,34.)
            xx = torch.tensor([3.5,11.5,19.5,27.5,33.5])+j
            torch.testing.assert_close(out[k,0], yy[:,None]+2*xx[None,:])


class GrayDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            cls.tiles = DepthModel(config(),load_pretrained=False)
            cls.y = torch.rand(37,65)
        cls.mask = torch.ones_like(cls.y,dtype=torch.bool)
        cls.mask[3:8,30:34]=False
        cls.origin,cls.sensor = (13,29),(101,201)

    def build(self,mode):
        self.tiles.zero_grad(set_to_none=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            return GrayTiles(self.tiles,config(train_tiles=mode))

    @torch.no_grad()
    def test_raw_tiles_and_microbatch(self):
        net = self.build('frozen').eval()
        maps, edge, plan, diagnostics = predict(net,self.y,self.mask,self.origin,self.sensor)
        raw = tiled_predict(self.tiles,self.y,net.c,self.origin,self.sensor)
        np.testing.assert_allclose(maps['A'],raw.numpy(),rtol=1.e-6,atol=1.e-6)
        self.assertEqual(set(maps),set('ABCDE'))
        self.assertEqual(edge.shape,(5,9))
        self.assertTrue(((0<=edge)&(edge<=1)).all())
        self.assertEqual(plan,tile_plan(self.y.shape,net.c))
        starts, edges = lattice(plan['starts_y'],plan['starts_x'])
        self.assertEqual(diagnostics['all']['pairs'],len(edges))
        for value in maps.values():
            self.assertEqual(value.shape,(37,65))
            self.assertTrue(np.isfinite(value).all())
            np.testing.assert_allclose(value[~self.mask.numpy()],maps['A'][~self.mask.numpy()])
        net.c['inference_batch_size'] = 1
        again = predict(net,self.y,self.mask,self.origin,self.sensor)[0]
        for k,v in maps.items():
            np.testing.assert_allclose(v,again[k],rtol=2.e-5,atol=2.e-5)
        # Training with frozen DA and no controls must implement the same E as evaluation.
        net.train()
        _,a = net(self.y,self.mask,self.origin,self.sensor,starts,edges,controls=False)
        net.eval()
        net.c['inference_batch_size']=4
        _,b = net(self.y,self.mask,self.origin,self.sensor,starts,edges,controls=True)
        for k in ('A','C','E'):
            torch.testing.assert_close(a[k],b[k],rtol=2.e-5,atol=2.e-5)

    def test_gradient_and_freezing(self):
        starts, edges = lattice([0,10],[0,29])
        for mode in ('frozen','decoder','all'):
            with self.subTest(mode=mode):
                net = self.build(mode).train()
                self.assertEqual(net.tiles.training,mode!='frozen')
                self.assertEqual(net.tiles.da.pretrained.training,mode=='all')
                self.assertEqual(any(p.requires_grad for p in net.tiles.da.pretrained.parameters()),mode=='all')
                self.assertEqual(any(p.requires_grad for p in net.tiles.da.depth_head.parameters()),mode!='frozen')
                scene, out = net(self.y,self.mask,self.origin,self.sensor,starts,edges)
                gt = torch.where(self.y>.5,2.,5.)
                gt[~self.mask] = float('nan')
                depth, edge = supervision(scene,gt,self.mask,net.c)
                # Unequal weights ensure a nontrivial gradient of the zero-sum shift.
                loss = out['E'][0].mean()+.3*out['E'][-1].mean()+depth+edge
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                def active(module):
                    grads = [p.grad for p in module.parameters() if p.grad is not None]
                    self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                    return any(bool(g.abs().sum()>0) for g in grads)
                for module in (net.graph,net.stem,net.encoder,net.edges,net.local,net.scene_depth):
                    self.assertTrue(active(module))
                self.assertEqual(active(self.tiles.da.depth_head),mode!='frozen')
                self.assertEqual(active(self.tiles.da.pretrained),mode=='all')
                self.assertFalse(self.tiles.da.depth_head.scratch.output_conv2[1]._forward_hooks)

    def test_tap_cleanup_and_single_window(self):
        net = self.build('frozen').eval()
        y, m = self.y[:19,:21], self.mask[:19,:21]
        maps,_,_,diag = predict(net,y,m,self.origin,self.sensor)
        self.assertEqual(diag['all']['pairs'],0)
        np.testing.assert_allclose(maps['C'],maps['E'])
        with patch.object(net.tiles,'forward_tiles',side_effect=RuntimeError('test failure')):
            with self.assertRaisesRegex(RuntimeError,'test failure'):
                predict(net,y,m,self.origin,self.sensor)
        self.assertFalse(net.tiles.da.depth_head.scratch.output_conv2[1]._forward_hooks)


if __name__=='__main__':
    unittest.main()
