"""A native-pitch convolutional pyramid with coarse self-attention and a dense DPT-style head."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from psf_correlation import SparseCorrelation
from psf_lite import LocalBlock


def validate_dpt(c):
    if c.get('spatial_mode') != 'tiles':
        raise ValueError("psf_dpt requires spatial_mode='tiles' to preserve native PSF spacing")
    if c.get('use_refiner'):
        raise ValueError('psf_dpt already has a full-resolution depth head. Set use_refiner=False.')
    n = c.get('psf_dpt_width', 32)
    if type(n) is not int or n < 8 or n % 8:
        raise ValueError('psf_dpt_width must be a positive multiple of 8')
    if type(c.get('psf_dpt_use_corr', True)) is not bool:
        raise ValueError('psf_dpt_use_corr must be True or False')
    k = c.get('psf_depth_bins', 43)
    if type(k) is not int or k < 2:
        raise ValueError('psf_depth_bins must be an integer >= 2')
    if not 0 < c['depth_min'] < c['depth_max'] < math.inf:
        raise ValueError('psf_dpt requires finite 0 < depth_min < depth_max')


def _pack(x, factor):
    h, w = x.shape[-2:]
    if h % factor or w % factor:
        x = F.pad(x, (0, -w % factor, 0, -h % factor), mode='replicate')
    return F.pixel_unshuffle(x, factor)


def _up(x, hw):
    # Exact 2x spacing with the padding removed from the bottom/right only.
    return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)[..., :hw[0], :hw[1]]


class Reduce(nn.Module):
    """A learned 2x2 patch embedding on the same grid as the coordinate prior."""
    def __init__(self, source, dest):
        super().__init__()
        self.proj = nn.Conv2d(source, dest, 2, stride=2)

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2), mode='replicate')
        return F.silu(self.proj(x))


class AttentionBlock(nn.Module):
    """Self-attention over every token in one window, at 1/32 resolution only."""
    def __init__(self, dim):
        super().__init__()
        self.heads = 4
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim*2),
                                 nn.GELU(), nn.Linear(dim*2, dim))

    def forward(self, x):
        b, count, dim = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, count, 3, self.heads, dim//self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(y.transpose(1, 2).reshape(b, count, dim))
        return x + self.ffn(x)


class DPTEncoder(nn.Module):
    def __init__(self, n, c):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(4, n, 3, padding=1), nn.SiLU(), LocalBlock(n))
        self.reduce4 = Reduce(n, 2*n)
        self.bank = self.optics = None
        if c.get('psf_dpt_use_corr', True):
            self.bank = SparseCorrelation(c.get('psf_corr_lags', (2, 3, 5, 7)), c.get('psf_noise_floor', .01))
            self.optics = nn.Sequential(nn.Conv2d(16+self.bank.channels, 2*n, 1),
                                        nn.SiLU(), LocalBlock(2*n))
        self.stage4 = LocalBlock(2*n)
        self.stage8 = nn.Sequential(Reduce(2*n, 4*n), LocalBlock(4*n), LocalBlock(4*n))
        self.stage16 = nn.Sequential(Reduce(4*n, 8*n), LocalBlock(8*n), LocalBlock(8*n))
        self.reduce32 = Reduce(8*n, 8*n)
        self.spatial = nn.Conv2d(8*n, 8*n, 3, padding=1, groups=8*n)
        self.transformer = nn.Sequential(*(AttentionBlock(8*n) for _ in range(4)), nn.LayerNorm(8*n))

    def forward(self, y, position, overview):
        x2 = self.stem(_pack(y, 2))
        x4 = self.reduce4(x2)
        if self.bank is not None and not overview:
            # Optical offsets are calibrated at native sensor pitch only.
            high, corr = self.bank(y)
            x4 = x4 + self.optics(torch.cat((_pack(high, 4), corr), dim=1))
        if position is not None:
            x4 = x4 + position
        x4 = self.stage4(x4)
        x8 = self.stage8(x4)
        x16 = self.stage16(x8)
        x32 = self.reduce32(x16)
        tokens = (x32 + self.spatial(x32)).flatten(2).transpose(1, 2)
        x32 = self.transformer(tokens).transpose(1, 2).reshape_as(x32)
        return x2, x4, x8, x16, x32


class FeatureFusion(nn.Module):
    """Reassemble coarse features and refine with a spatial skip at the next scale."""
    def __init__(self, deep, shallow):
        super().__init__()
        self.project = nn.Conv2d(deep, shallow, 1)
        self.skip = LocalBlock(shallow)
        self.mix = LocalBlock(shallow)

    def forward(self, x, skip):
        return self.mix(_up(self.project(x), skip.shape[-2:]) + self.skip(skip))


class DenseDecoder(nn.Module):
    def __init__(self, n, bins, near, far):
        super().__init__()
        self.up16 = FeatureFusion(8*n, 8*n)
        self.up8 = FeatureFusion(8*n, 4*n)
        self.up4 = FeatureFusion(4*n, 2*n)
        self.up2 = FeatureFusion(2*n, n)
        self.reduce = nn.Conv2d(n, n//2, 1)
        self.regress = nn.Sequential(
            nn.Conv2d(n//2, n//2, 3, padding=1, groups=n//2), nn.SiLU(),
            nn.Conv2d(n//2, n//2, 1), nn.SiLU(), nn.Conv2d(n//2, 1, 1))
        nn.init.constant_(self.regress[-1].bias, min(3., (near + far)/2))
        self.classify = nn.Conv2d(2*n, bins, 1)
        self.register_buffer('centres', torch.linspace(near, far, bins)[None, :, None, None], persistent=False)

    def forward(self, features, hw, return_aux):
        x2, x4, x8, x16, x32 = features
        z16 = self.up16(x32, x16)
        z8 = self.up8(z16, x8)
        z4 = self.up4(z8, x4)
        z2 = self.up2(z4, x2)
        dense = _up(self.reduce(z2), hw)
        depth = F.softplus(self.regress(dense)[:, 0].float())
        if not return_aux:
            return depth
        # This head never determines or limits the final per-pixel depth.
        logits = self.classify(z4).float()
        coarse = (logits.softmax(1) * self.centres).sum(1)
        return depth, dict(logits=logits, coarse_m=coarse)


class PSFDPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        validate_dpt(c)
        n = c.get('psf_dpt_width', 32)
        self.encoder = DPTEncoder(n, c)
        self.decoder = DenseDecoder(n, c.get('psf_depth_bins', 43), c['depth_min'], c['depth_max'])

    def forward(self, measurement, position=None, *, overview=False, return_aux=False):
        features = self.encoder(measurement[:, None], position, overview)
        return self.decoder(features, measurement.shape[-2:], return_aux)
