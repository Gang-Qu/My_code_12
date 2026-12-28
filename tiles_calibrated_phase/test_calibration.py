import json
from pathlib import Path
import unittest

import numpy as np
import tifffile
import torch

if __package__:
    from .run_calibrate import SETTINGS, run, calibrate
else:
    from run_calibrate import SETTINGS, run, calibrate
from phase_guided_tiles import test_inputs as fixture
from reconstruct_real import reconstruct


class PhaseBase(unittest.TestCase):
    def setUp(self):
        y,x = np.mgrid[:144,:239].astype('f')
        self.p = 1+2*x/239+.3*y/144+.85*(y>=64).astype('f')
        self.valid = np.ones_like(self.p,bool)
        self.c = dict(SETTINGS,fit_step_px=3)
        self.conf = np.ones_like(self.p[::3,::3])
        self.t = self.p*1.55+.24

    def solve(self,t):
        return calibrate(self.p,t,self.valid,self.conf,self.c)

    def test_positive_scale_and_non_grid_edge(self):
        z,d = self.solve(self.t)
        self.assertAlmostEqual(d['gain'],1.55,places=5)
        self.assertAlmostEqual(d['offset_m'],.24,places=5)
        np.testing.assert_array_equal(z['A'],self.p)
        np.testing.assert_array_equal(z['B'],self.t)
        for k in 'CDE':
            np.testing.assert_allclose(z[k],self.t,atol=3e-6)
            self.assertEqual(np.argmax(np.diff(z[k][:,67])),63)
        # Arbitrarily change reference pixels outside sampled anchors.
        # Copying raw Tiles or correcting Tiles would propagate these bars.
        bad = self.t.copy()
        bad[:,1::3] += 3
        changed,_ = self.solve(bad)
        for k in 'ACDE':
            np.testing.assert_array_equal(changed[k],z[k])
        self.assertFalse(np.array_equal(z['B'],changed['B']))

    def test_non_linear_and_spatial_calibration(self):
        true = 1+.38*self.p**2+np.linspace(0,.35,len(self.p),dtype='f')[:,None]
        z,d = self.solve(true)
        mae = {k:float(np.abs(v-true).mean()) for k,v in z.items()}
        self.assertLess(mae['D'],mae['C']*.6)
        self.assertLess(mae['E'],mae['D'])
        self.assertLessEqual(np.abs(z['E']-z['D']).max(),self.c['local_limit_m']+2e-6)
        for key in ('global_curve_m','local_curves_m'):
            slopes = np.diff(d[key],axis=-1)/np.diff(d['phase_knots_m'])
            self.assertTrue((slopes>=self.c['gain_min']-1e-8).all())
            self.assertTrue((slopes<=self.c['gain_max']+1e-8).all())

    def test_sparse_anchors_missing_reference_and_bound(self):
        self.conf[:,20:]=0
        self.valid[:3,:]=False
        bad = self.t.copy()
        bad[:,60:]=44
        z,info = self.solve(bad)
        self.assertGreater(info['nodes_using_global'],0)
        for k in 'CDE':
            np.testing.assert_array_equal(z[k][:3],self.p[:3])
            np.testing.assert_allclose(z[k][3:],self.t[3:],atol=5e-6)

    def test_no_structure_or_wrong_order_keeps_phase(self):
        for p,t in [(self.p,10-self.t),(np.ones_like(self.p)*2,self.t),
                    (self.p,np.zeros_like(self.t))]:
            z,d = calibrate(p,t,self.valid,self.conf,self.c)
            self.assertIn('fallback',d)
            for k in 'CDE':
                np.testing.assert_array_equal(z[k],p)

    def test_no_sharp_tile_jumps_transferred(self):
        t = self.t.copy()
        t[:,100:]+= .5
        z,_ = self.solve(t)
        self.assertGreater(float(np.mean(z['B'][:,100]-z['B'][:,99])),.5)
        for k in 'CDE':
            self.assertLess(np.max(np.abs(z[k][:,100]-z[k][:,99])),.05)

    def test_no_gt_inference_and_checkpoint_replay(self):
        fixture_case = fixture.TwoRuns()
        self.addCleanup(fixture_case.doCleanups)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(333)
            fixture_case.setUp()
        cfg = {k:v for k,v in fixture_case.cfg.items() if k in SETTINGS}
        cfg.update(mode='both',output=str(fixture_case.root/'runs'),save_depth_tiff=True,
                   zoom_hw=[23,23],fit_step_px=3,preview_width=360)
        out = run(cfg)
        for split in ('sim','real'):
            base = out/split
            frame = base/'frames'/'scene'
            for name in ['diagnostics.json','metrics.json','comparison.png','calibration.png','zoom.png']:
                self.assertTrue((frame/name).is_file())
            self.assertEqual((frame/'error.png').exists(),split=='sim')
            scores = json.loads((base/'summary.json').read_text())
            self.assertEqual(list(scores),list('ABCDE'))
            for key in scores:
                self.assertEqual('mae_m' in scores[key],split=='sim')
                z = tifffile.imread(frame/f'{key}_depth_m.tiff')
                self.assertEqual(z.shape,(39,61))
                if split=='sim':
                    other = tifffile.imread(out/'real'/'frames'/'scene'/f'{key}_depth_m.tiff')
                    np.testing.assert_allclose(z,other,atol=2e-5)
                    self.assertEqual(scores[key]['valid_pixels'],39*61-4)
        y = tifffile.imread(Path(cfg['val_y'])/'scene.tiff')[2:41,2:63].copy()
        pc = torch.load(cfg['phase_checkpoint'],map_location='cpu',weights_only=True)['config']
        base = reconstruct(fixture_case.phase,y,dict(pc,inference_batch_size=cfg['phase_batch_size']),'cpu')
        np.testing.assert_array_equal(base,tifffile.imread(out/'sim'/'frames'/'scene'/'A_depth_m.tiff'))


if __name__=='__main__':
    unittest.main()
