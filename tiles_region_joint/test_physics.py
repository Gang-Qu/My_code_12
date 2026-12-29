"""CPU checks against the original Global Basis full-frame optical operator."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
import data
from tiles_region_joint.physics import DEFAULTS, PhysicsLoss, _import_basis


class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = os.environ.get('GLOBAL_BASIS_ROOT',DEFAULTS['basis_root'])
        if not (Path(cls.root)/'run_basis.py').is_file():
            raise unittest.SkipTest('Set GLOBAL_BASIS_ROOT to My_code_11/psf_global_basis')
        cls.basis, cls.operator = _import_basis(cls.root)

    def setUp(self):
        torch.manual_seed(721)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'field.pt'
        self.sensor = (50,62)
        self.origin = (9,11)
        self.window = (slice(3,24),slice(7,33))
        self.starts = [(self.origin[1]-1+3,self.origin[0]-1+7)]
        self.x = torch.rand(32,39)
        self.z = 2.5+torch.rand_like(self.x)
        self.cfg = dict(basis_root=self.root,basis_checkpoint=self.path,
                        physics_roi_hw=[7,9],physics_block_hw=[3,4],physics_tile_pixels=32,
                        physics_check_mae=2e-6,physics_rois=2)

    def fixture(self,mode='dense',kernel=(4,6)):
        reference = None
        if mode=='depth_reference':
            reference = dict(reference_z=torch.tensor([-1.,-.2,.7,1.]),
                             reference_xy=torch.rand(4,2)*.5,
                             reference_amplitude=torch.rand(4,kernel[0]*kernel[1]),
                             support_z=torch.tensor([-1.,1.]),support_maps=torch.rand(2,3,3))
        model = self.basis.GlobalBasisField(kernel,4,(4,4,5),mode,reference_calibration=reference)
        with torch.no_grad():
            model.coefficients.weight.normal_(std=3)
            if reference:
                model.reference.values.normal_()
        ck = dict(sensor_hw=self.sensor,depth_range_m=(.6,9.),kernel_hw=kernel,
                  field_variant=model.variant,basis_rank=model.rank,anchors_xyz=model.anchors_xyz,
                  coordinate_mode=mode,state_dict=model.state_dict(),development_sha256=[],
                  reference_depth_interpolation='cubic')
        torch.save(ck,self.path)
        out = StringIO()
        with redirect_stdout(out):
            loss = PhysicsLoss(self.cfg,'cpu')
        n = sum(p.numel() for p in model.parameters())
        self.assertIn(f'{n:,}/{n:,}',out.getvalue())
        self.assertIs(sys.modules['data'],data)
        self.assertNotIn('joint_operator',sys.modules)
        ref = self.operator(model,ck,self.x.shape,self.origin,'cpu',self.cfg['physics_block_hw'],300)
        measured = ref.forward(self.x,self.z)
        self.xw,self.yw,self.zw = [q[self.window][None] for q in (self.x,measured,self.z)]
        self.valid = torch.ones_like(self.zw,dtype=torch.bool)
        return loss

    def evaluate(self,loss,pred):
        return loss(pred,self.xw,self.yw,self.zw,self.valid,self.starts,self.sensor,random.Random(19))

    def test_native_registration_and_depth_vjp(self):
        for mode,kernel in [('dense',(4,6)),('multiscale',(3,5)),('depth_reference',(6,5))]:
            with self.subTest(mode=mode):
                loss = self.fixture(mode,kernel)
                base,stats = self.evaluate(loss,self.zw)
                self.assertLess(base.item(),2e-6)
                self.assertEqual(stats['rois'],2)
                self.assertGreater(stats['probe_plus_mae'],stats['gt_mae'])
                self.assertGreater(stats['probe_minus_mae'],stats['gt_mae'])
                json.dumps(stats,allow_nan=False)
                pred = (self.zw+.31).requires_grad_()
                value,stats = self.evaluate(loss,pred)
                value.backward()
                self.assertTrue(torch.isfinite(pred.grad).all())
                self.assertGreater(pred.grad.abs().max().item(),1e-6)
                self.assertTrue(all(p.grad is None and not p.requires_grad for p in loss.model.parameters()))
                direction = pred.grad/pred.grad.abs().max()
                dz = (pred.grad*direction).sum()
                h = .002
                lo,hi = [self.evaluate(loss,pred.detach()+a*direction)[0] for a in (-h,h)]
                torch.testing.assert_close((hi-lo)/(2*h),dz,atol=3e-5,rtol=.02)
                self.assertNotIn('probe_minus_mae',stats)

    def test_no_roi_and_incorrect_radiometry(self):
        loss = self.fixture()
        pred = (self.zw+.31).requires_grad_()
        self.valid[:,:,::4] = False
        zero,stats = self.evaluate(loss,pred)
        zero.backward()
        self.assertEqual(stats['rois'],0)
        self.assertEqual(float(pred.grad.abs().sum()),0.)
        self.valid.fill_(True)
        self.xw.fill_(.25)
        self.assertEqual(self.evaluate(loss,pred)[1]['rois'],0)
        self.xw.uniform_()
        with self.assertRaisesRegex(ValueError,'closure MAE'):
            self.evaluate(loss,pred)

    def test_clamp_and_optical_tags(self):
        loss = self.fixture()
        tags = dict(scene_output_format='float32',checkpoint_sha256=loss.sha256,
                    scene_block_hw=[3,4],sensor_hw=list(self.sensor),scene_depth_step_m=0.)
        loss.validate_optics(tags)
        for name,value in (('scene_output_format','uint8'),('scene_depth_step_m',.1),
                           ('throughput_sha256','123'),('checkpoint_sha256','123'),
                           ('scene_block_hw',[1,1]),('sensor_hw',[45,56])):
            with self.assertRaisesRegex(ValueError,name):
                loss.validate_optics({**tags,name:value})
        pred = (self.zw+10.).requires_grad_()
        value,info = self.evaluate(loss,pred)
        value.backward()
        self.assertEqual(info['clipped_fraction'],1.)
        self.assertEqual(pred.grad.abs().sum().item(),0.)
        self.starts = [(99,99)]
        with self.assertRaisesRegex(ValueError,'outside'):
            self.evaluate(loss,pred)


if __name__=='__main__':
    unittest.main()
