"""Native-pitch depth from scene context and normalized optical correlations."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from psf_correlation import SparseCorrelation
from psf_lite import LocalBlock, Up, down


def validate_corr(c):
    if c.get('spatial_mode') != 'tiles':
        raise ValueError("psf_corr requires spatial_mode='tiles' to preserve optical displacements")
    if c.get('use_refiner'):
        raise ValueError('psf_corr has its own depth refinement. Set use_refiner=False.')
    for key, default, minimum in [('psf_corr_width', 16, 4), ('psf_depth_bins', 43, 2)]:
        if type(c.get(key, default)) is not int or c.get(key, default) < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}')
    if not 0 < c['depth_min'] < c['depth_max'] < math.inf:
        raise ValueError('psf_corr requires finite 0 < depth_min < depth_max')


class CorrEncoder(nn.Module):
    def __init__(self, n, lags, noise_floor):
        super().__init__()
        self.bank = SparseCorrelation(lags, noise_floor)
        self.scene = nn.Sequential(nn.Conv2d(1, n, 3, padding=1), nn.SiLU(), LocalBlock(n))
        # Keep all 16 locally normalized pixels per cell as well as the sparse bank.
        self.optics = nn.Sequential(nn.Conv2d(16 + self.bank.channels, n, 1),
                                    nn.SiLU(), LocalBlock(n))
        self.fuse = nn.Sequential(nn.Conv2d(2*n, 2*n, 3, padding=1), nn.SiLU(), LocalBlock(2*n))
        self.eighth = down(2*n, (1, 1))
        self.sixteenth = down(4*n, (1, 2, 1))
        self.context = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(8*n, 8*n, 1), nn.SiLU())

    def forward(self, y, position, overview):
        scene = self.scene(F.avg_pool2d(y, 4, 4, ceil_mode=True))
        if overview:
            # Downsampling an entire scene changes PSF pitch. Only interpret
            # its large-scale appearance, never its lags as native displacements.
            optical = torch.zeros_like(scene)
        else:
            high, corr = self.bank(y)
            h, w = y.shape[-2:]
            high = F.pad(high, (0, -w % 4, 0, -h % 4), mode='replicate')
            optical = self.optics(torch.cat((F.pixel_unshuffle(high, 4), corr), dim=1))
        x4 = self.fuse(torch.cat((scene, optical), dim=1))
        if position is not None:
            x4 = x4 + position
        x8 = self.eighth(x4)
        x16 = self.sixteenth(x8)
        return x4, x8, x16 + self.context(x16)


def initial_stencil():
    """Start the learned convex upsampler near 4x bilinear interpolation."""
    u = (torch.arange(4).float() + .5) / 4 - .5
    axis = (1 - (torch.arange(-1, 2)[:, None] - u).abs()).relu()
    return torch.einsum('iy,jx->ijyx', axis, axis).reshape(9, 16).clamp_min(1e-4).log()


class CorrDecoder(nn.Module):
    def __init__(self, n, bins, near, far):
        super().__init__()
        self.up8, self.up4 = Up(4*n), Up(2*n)
        self.classify = nn.Conv2d(2*n, bins, 1)
        self.register_buffer('centres', torch.linspace(near, far, bins)[None, :, None, None], persistent=False)
        self.limit = min(.5 * (far-near)/(bins-1), .9 * near)
        self.guide = nn.Sequential(nn.Conv2d(2*n + 1, n, 3, padding=1), nn.SiLU())
        # Nine neighbours and one continuous residual per 4x4 subpixel.
        self.refine = nn.Conv2d(n, 10*16, 1)
        nn.init.zeros_(self.refine.weight)
        nn.init.zeros_(self.refine.bias)
        with torch.no_grad():
            self.refine.bias[:9*16].copy_(initial_stencil().flatten())

    def forward(self, features, hw, overview, return_aux):
        x4, x8, x16 = features
        x = self.up4(self.up8(x16, x8), x4)
        logits = self.classify(x).float()
        prob = logits.softmax(1)
        coarse = (prob * self.centres).sum(1)
        h, w = hw
        if overview:
            return F.interpolate(coarse[:, None], scale_factor=4, mode='bilinear',
                                 align_corners=False)[:, 0, :h, :w]
        # Peak posterior mass is a feature, not a calibrated probability of correctness.
        confidence = prob.amax(1, keepdim=True)
        guide = self.guide(torch.cat((x, confidence.to(x.dtype)), dim=1))
        b, _, rows, cols = guide.shape
        raw = self.refine(guide).float().reshape(b, 10, 16, rows, cols)
        weights = raw[:, :9].softmax(1)
        neighbours = F.unfold(F.pad(coarse[:, None], (1, 1, 1, 1), mode='replicate'), 3)
        neighbours = neighbours.reshape(b, 9, 1, rows, cols)
        # No direct path from the gray measurement to the output residual.
        fine = (weights * neighbours).sum(1) + self.limit * raw[:, 9].tanh()
        depth = F.pixel_shuffle(fine, 4)[:, 0, :h, :w]
        if not return_aux:
            return depth
        return depth, dict(logits=logits, coarse_m=coarse, confidence=confidence[:, 0])


class PSFCorr(nn.Module):
    def __init__(self, c):
        super().__init__()
        validate_corr(c)
        n = c.get('psf_corr_width', 16)
        self.encoder = CorrEncoder(n, c.get('psf_corr_lags', (2, 3, 5, 7)),
                                   c.get('psf_noise_floor', .01))
        self.decoder = CorrDecoder(n, c.get('psf_depth_bins', 43), c['depth_min'], c['depth_max'])

    def forward(self, measurement, position=None, *, overview=False, return_aux=False):
        features = self.encoder(measurement[:, None], position, overview)
        return self.decoder(features, measurement.shape[-2:], overview, return_aux)
