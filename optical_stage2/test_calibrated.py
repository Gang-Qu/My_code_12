"""Small analytical Global Basis fixture, actual Stage 1 encoding and subprocess cache."""
from hashlib import sha256
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

if __package__:
    from .calibrated import OpticalProbe
else:
    from calibrated import OpticalProbe


BASIS = Path(__file__).resolve().parents[2]/'My_code_11'/'psf_global_basis'
MATCH = BASIS/'optical_stage1'/'optical_match.py'


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(MATCH.is_file(), 'requires sibling My_code_11/psf_global_basis')
class CalibratedTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        spec = importlib.util.spec_from_file_location('_stage1_match_test', MATCH)
        match = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(match)
        self.describe = match.template_features
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            self.net = match.Ranker(32).eval()
        self.cfg = dict(checkpoint=root/'field.pt', probe_checkpoint=root/'probe.pt',
                        cache_dir=root/'cache', optical_batch=4, stride=16, query_batch=2)
        mean = torch.zeros(7, 7)
        mean[3, 3] = 1
        delta = torch.zeros(7, 7)
        delta[1, 2] = 1
        # A linear combination of x,y,z Gaussian interpolation weights controls the side peak.
        a,b,c = torch.meshgrid(*[torch.arange(2.)]*3, indexing='ij')
        weights = .1 + .5*a + .05*b + .3*c
        state = {'mean': mean.flatten(), 'basis': delta.reshape(1,-1),
                 'coefficients.weight': weights.reshape(1,8)}
        torch.save(dict(kernel_hw=(7,7), sensor_hw=(80,160), depth_range_m=(1., 3.),
                        field_variant='global_sqrt_basis_v1', basis_rank=1, anchors_xyz=(2,2,2),
                        state_dict=state, development_sha256=[]), self.cfg['checkpoint'])
        self.probe = dict(version=1, field_sha256=_digest(self.cfg['checkpoint']),
                          patch_size=32, depths_m=[1., 2., 3.], psf=self.net.state_dict())
        torch.save(self.probe, self.cfg['probe_checkpoint'])

    def _expected(self, x, y, patch_image):
        # For 2 Gaussian samples (centres -1 and +1), weight of +1 = sigmoid(t/2).
        levels = torch.tensor([-1., 0., 1.])
        coef = .1 + .5*torch.sigmoid(torch.tensor((x-1)/159-.5))
        coef = coef + .05*torch.sigmoid(torch.tensor((y-1)/79-.5)) + .3*(levels/2).sigmoid()
        psfs = torch.zeros(1,3,7,7)
        psfs[:,:,3,3], psfs[:,:,1,2] = 1., coef.square()
        psfs /= psfs.sum((-1,-2), keepdim=True)
        table, _ = self.describe(psfs, [[x,y]], [1.,2.,3.], (80,160), (1.,3.))
        return self.net(patch_image, table, torch.tensor([0]))[0]

    def test_subprocess_origin_raw_logits_and_cache(self):
        p = OpticalProbe(self.cfg, 'cpu')
        self.assertEqual(p.sensor_hw, (80,160))
        self.assertEqual(p.depths_m, [1.,2.,3.])
        self.assertEqual(p.signature['field_sha256'], self.probe['field_sha256'])
        y = torch.rand((1,1,48,49), generator=torch.Generator().manual_seed(9))
        features = p.extract(y, (13, 99), (80,160))
        self.assertEqual(features.shape, (1,5,3,4))
        # Native patch [8:40,8:40] has geometric centre at 23.5 pixels, plus ROI and one-based indexing.
        interior = y[...,8:40,8:40]
        torch.testing.assert_close(features[0,:3,1,1], self._expected(123.5,37.5,interior), atol=2e-5, rtol=1e-5)
        self.assertAlmostEqual(float(features[0,3,1,1]), float(interior.std(unbiased=False)), places=6)
        self.assertEqual(float(features[0,4,1,1]), 1.)
        self.assertEqual(float(features[0,4,0,0]), 24*24/1024)
        self.assertEqual(float(features[0,4,-1,-1]), 24*9/1024)
        # The tail window is padded, its template x is clamped to last valid sensor column.
        tail = torch.nn.functional.pad(y[...,24:,40:], (0,23,0,8), mode='replicate')
        torch.testing.assert_close(features[0,:3,-1,-1], self._expected(148.,53.5,tail), atol=2e-5, rtol=1e-5)
        layer = torch.nn.Conv2d(5,1,1)
        layer(features).square().mean().backward()
        self.assertTrue(layer.weight.grad.abs().sum() > 0)
        self.assertFalse(any(t.requires_grad for t in p.net.parameters()))
        reloaded = OpticalProbe(dict(self.cfg, optical_batch=5), 'cpu')
        with patch('subprocess.run', side_effect=AssertionError('unexpected cache miss')):
            torch.testing.assert_close(reloaded.extract(y, (13,99), (80,160)), features, atol=1e-5, rtol=1e-5)
            with self.assertRaisesRegex(AssertionError,'cache miss'):
                reloaded.extract(y, (12,99), (80,160))

    def test_invalid_metadata(self):
        p = OpticalProbe(self.cfg, 'cpu')
        y = torch.zeros(1,1,64,64)
        with self.assertRaisesRegex(ValueError, 'sensor_hw'):
            p.extract(y, (0,0), (64,64))
        with self.assertRaisesRegex(ValueError, 'outside sensor'):
            p.extract(y, (30,0), (80,160))
        with self.assertRaisesRegex(ValueError, 'stride'):
            OpticalProbe(dict(self.cfg, stride=17), 'cpu')
        torch.save(dict(self.probe, field_sha256='incorrect'), self.cfg['probe_checkpoint'])
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            OpticalProbe(self.cfg, 'cpu')


if __name__ == '__main__':
    unittest.main()
