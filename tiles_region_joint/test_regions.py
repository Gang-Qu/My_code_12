import unittest

import numpy as np
import torch

if __package__:
    from .regions import region_loss, validate
else:
    from regions import region_loss, validate


class SurfaceConsistency(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(region_min_side_px=1, region_min_overlap_px=1)
        self.gt = np.full((2,7,11), 3., dtype=np.float32)
        self.valid = np.ones_like(self.gt, dtype=bool)
        self.starts = [(17,29),(17,37)]

    def test_overlap_agrees_but_interiors_drift(self):
        for vertical in (False,True):
            for swap in (False,True):
                starts = self.starts
                gt, ok = self.gt, self.valid
                offset = np.zeros_like(gt)
                offset[0,:,:8], offset[1,:,3:] = .25,-.25
                if vertical:
                    gt, ok, offset = (a.transpose(0,2,1) for a in (gt,ok,offset))
                    starts = [(x,y) for y,x in starts]
                if swap:
                    gt, ok, offset = (a[::-1] for a in (gt,ok,offset))
                    starts = starts[::-1]
                pred = torch.tensor(gt+offset,requires_grad=True)
                value, stats = region_loss(pred, gt, ok, starts, self.cfg)
                self.assertEqual(stats, dict(regions=1, region_pairs=1, region_pixels=112))
                self.assertAlmostEqual(value.item(),.5)
                value.backward()
                np.testing.assert_allclose(pred.grad.numpy(),np.sign(offset)/56)

    def test_slope_and_common_bias(self):
        q = np.arange(19,dtype=np.float32)*.1 + 1.
        self.gt[0], self.gt[1] = q[:11], q[8:]
        value, stats = region_loss(torch.tensor(self.gt+.5), self.gt, self.valid,
                                   self.starts, self.cfg)
        self.assertEqual(stats['regions'],1)
        self.assertAlmostEqual(value.item(),0.,places=6)
        # Local quantization jump now exceeds the allowed step.
        _, stats = region_loss(torch.tensor(self.gt), self.gt, self.valid, self.starts,
                               dict(self.cfg, region_jump_m=.05))
        self.assertEqual(stats['regions'],0)

    def test_distinct_surfaces_do_not_cancel_opposite_errors(self):
        self.gt[:,2:] = 5
        pred = torch.tensor(self.gt)
        pred[0,:2,:8] += 1.
        pred[0,2:,:8] -= .4
        value, stats = region_loss(pred,self.gt,self.valid,self.starts,self.cfg)
        self.assertEqual(stats['regions'],2)
        self.assertAlmostEqual(value.item(),.7,places=6)
        value, stats = region_loss(pred,self.gt,self.valid,self.starts,
                                   dict(self.cfg,region_min_side_px=17))
        self.assertEqual(stats['regions'],1)
        self.assertAlmostEqual(value.item(),.4,places=6)

    def test_invalid_band_disagreement_and_no_support(self):
        self.gt[0,0,8] = 6.
        with self.assertRaisesRegex(ValueError,'Overlapping GT'):
            region_loss(torch.tensor(self.gt),self.gt,self.valid,self.starts,self.cfg)
        self.valid[0,0,8] = False
        self.gt[0,:,9] = np.nan  # Invalid in A alone breaks the entire link.
        for starts in (self.starts, [(0,0),(7,0)], [(0,0),(0,0)]):
            pred = torch.tensor(self.gt,requires_grad=True)
            value, stats = region_loss(pred,self.gt,self.valid,starts,self.cfg)
            self.assertEqual(stats['regions'],0)
            self.assertEqual(value.item(),0.)
            value.backward()
            self.assertFalse(pred.grad.any())

    def test_holes_diagonal_offsets_and_extra_window(self):
        # Overlap 5*7 pixels. Exclude one invalid sample in each exclusive side.
        gt = np.full((3,7,11), 2., np.float32)
        ok = np.ones_like(gt,bool)
        gt[0,0,0], gt[1,-1,-1] = np.nan, np.inf
        gt[2] = np.nan
        pred = torch.tensor(gt,requires_grad=True)
        starts = [(30,40),(32,44),(0,0)]
        value, stats = region_loss(pred,gt,ok,starts,self.cfg)
        self.assertEqual(stats, dict(regions=1,region_pairs=1,region_pixels=82))
        self.assertEqual(value.item(),0.)
        value.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertFalse(pred.grad[2].any())
        _, stats = region_loss(pred,gt,ok,starts,dict(self.cfg,region_min_overlap_px=36))
        self.assertEqual(stats['regions'],0)

    def test_multiple_pairs_and_gradient(self):
        gt = np.full((4,3,4), 2.,np.float64)
        ok = np.ones_like(gt,bool)
        pred = torch.tensor(gt)
        pred[0] += .4
        pred[3] += .8
        pred.requires_grad_()
        starts = [(2,1),(2,3),(2,1),(3,1)]
        def fn(z):
            return region_loss(z,gt,ok,starts,self.cfg)[0]
        value, stats = region_loss(pred,gt,ok,starts,self.cfg)
        self.assertEqual(stats['region_pairs'],2)
        self.assertAlmostEqual(value.item(),.6)
        self.assertTrue(torch.autograd.gradcheck(fn, (pred,),fast_mode=True))

    def test_settings_and_default_amplitude(self):
        for key, value in [('region_min_side_px',0),('region_jump_m',float('nan')),
                           ('region_min_overlap_px',True)]:
            with self.assertRaisesRegex(ValueError,key):
                validate({key:value})
        gt = np.full((2,40,71), 3., np.float32)
        pred = torch.tensor(gt, dtype=torch.float16)
        pred[0] += .125
        value, stats = region_loss(pred,gt,np.ones_like(gt,bool),[(5,7),(5,67)],{})
        self.assertEqual(stats['regions'],1)
        self.assertEqual(value.dtype,torch.float32)
        self.assertAlmostEqual(value.item(),.125)


if __name__ == '__main__':
    unittest.main()
