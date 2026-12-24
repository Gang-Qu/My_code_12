"""DA feature transport and local optical fusion at the original detector pitch."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from psf_correlation import SparseCorrelation, _box15


def validate_fusion(c):
    if c.get('spatial_mode') != 'phase' or c.get('depth_backend', 'da') != 'da':
        raise ValueError("phase_arch='fusion' requires spatial_mode='phase', depth_backend='da'")
    if c.get('training_input') != 'raw':
        raise ValueError("phase_arch='fusion' needs training_input='raw' for sensor metadata")
    if c.get('expected_hw') is not None or c.get('resize_before_inference_crop', False):
        raise ValueError("phase_arch='fusion' needs expected_hw=None and resize_before_inference_crop=False "
                         "to preserve native PSF spacing. A native center_crop_hw is allowed.")
    if c.get('phase_mask_mode') not in ('regular', 'fixed'):
        raise ValueError("phase_arch='fusion' requires phase_mask_mode='regular' or 'fixed'. "
                         "The learned exchange experiment remains available in phase_arch='legacy'.")
    if c.get('use_refiner', False):
        raise ValueError("phase_arch='fusion' replaces the old refiner. Set use_refiner=False.")
    rows = c.get('phase_refine_rows', 256)
    if type(rows) is not int or rows < 0 or rows % 4:
        raise ValueError("fusion: phase_refine_rows must be 0 or a positive multiple of 4")
    for k, default in [('phase_feature_channels', 4), ('phase_fusion_width', 24)]:
        if type(c.get(k, default)) is not int or c.get(k, default) < 1:
            raise ValueError(f'{k} must be a positive integer')
    for k, default in [('lr_phase_fusion', 1e-3), ('phase_aux_weight', .1), ('psf_noise_floor', .01)]:
        x = c.get(k, default)
        if type(x) not in (float, int) or not math.isfinite(x) or x < 0 or (not x and k != 'phase_aux_weight'):
            raise ValueError(f'Invalid {k}={x!r}. Only phase_aux_weight may be zero.')
    if type(c.get('phase_use_corr', True)) is not bool:
        raise ValueError('phase_use_corr must be True or False')


def check_origin(hw, origin, sensor):
    if len(origin) != 2 or len(sensor) != 2 or any(
            type(i) is not int or type(s) is not int or i < 0 or i+n > s
            for i, n, s in zip(origin, hw, sensor)):
        raise ValueError(f'sensor_origin_yx={origin} + frame {tuple(hw)} exceeds sensor_hw={sensor}')


def _cell_xy(hw, origin, sensor, device):
    """Mean absolute normalized detector y,x of each 4x4 cell, including partial cells."""
    def axis(n, start, full):
        left = torch.arange(0, n, 4, dtype=torch.float32, device=device)
        right = (left + 3).clamp_max(n-1)
        return (left + right + 2 * start) / max(full-1, 1) - 1
    y, x = (axis(n, i, s) for n, i, s in zip(hw, origin, sensor))
    return torch.stack(torch.broadcast_tensors(y[:, None], x[None, :]))[None]


def _pack4(x):
    h, w = x.shape[-2:]
    if h % 4 or w % 4:
        x = F.pad(x, (0, -w % 4, 0, -h % 4), mode='replicate')
    return F.pixel_unshuffle(x, 4)


def _expand4(x, hw):
    # Fixed spacing across partial cells and stripe boundaries.
    return F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)[..., :hw[0], :hw[1]]


class SpatialMix(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.mix = nn.Sequential(nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width),
                                 nn.SiLU(), nn.Conv2d(width, width, 1), nn.SiLU())

    def forward(self, x):
        return x + self.mix(x)


class PhaseFusion(nn.Module):
    """One spatially shared correction head, independent of the number of phases."""
    def __init__(self, c, in_channels):
        super().__init__()
        validate_fusion(c)
        self.features = c.get('phase_feature_channels', 4)
        self.width = c.get('phase_fusion_width', 24)
        self.use_xy = c.get('use_coordinate_prior', True)
        self.noise = c.get('psf_noise_floor', .01)
        self.bank = (SparseCorrelation(c.get('psf_corr_lags', (2, 3, 5, 7)), self.noise)
                     if c.get('phase_use_corr', True) else None)
        self.compress = nn.Conv2d(in_channels, self.features, 1)
        # Inputs at stride four: two packed 4x4 neighborhoods, DPT context,
        # mean depth, optional optical moments and absolute coordinates.
        n = 32 + self.features + 1 + 2 * int(self.use_xy) + (self.bank.channels if self.bank else 0)
        self.context = nn.Sequential(nn.Conv2d(n, self.width, 1), nn.SiLU(),
                                     *(SpatialMix(self.width, d) for d in (1, 2, 4)),
                                     nn.Conv2d(self.width, 4, 1))
        self.correct = nn.Sequential(nn.Conv2d(4 + self.features + 3, 8, 1), nn.SiLU(),
                                     nn.Conv2d(8, 1, 3, padding=1))
        # Exact DA identity at initialization, including relative depth calibration.
        nn.init.zeros_(self.correct[-1].weight)
        nn.init.zeros_(self.correct[-1].bias)
        if self.bank is not None:
            self.direction = nn.Sequential(
                nn.Conv2d(self.bank.channels - 1 + 2 * int(self.use_xy), self.width, 1), nn.SiLU(),
                nn.Conv2d(self.width, 1, 1, bias=False))
            nn.init.zeros_(self.direction[-1].weight)
        # Radius <= 14 (high-pass) or 7 + 2*lag + 16 (coarse moments),
        # plus 28 (dilated mix), resampling cells and final 3x3.
        radius = 68 + (2 * max(self.bank.lags) if self.bank else 0)
        self.halo = 4 * ((radius + 3) // 4)

    def _directional_residual(self, optical, xy):
        # Compare orientations within each lag and scale. Preserve the original
        # moments on the context path for round, asymmetric or truncated PSFs.
        mean = F.avg_pool2d(optical, 5, 1, 2, count_include_pad=False)
        b, _, h, w = mean.shape
        group = mean[:, 1:].reshape(b, -1, 4, h, w)
        diff = group - group.mean(dim=2, keepdim=True)
        # The correlation noise level is dimensionless. Use a single local
        # RMS for all lags so that weak lags do not each get unit amplitude.
        diff = diff.flatten(1, 2)
        direction = mean[:, :1] * diff * (diff.square().mean(1, keepdim=True) + .05**2).rsqrt()
        inputs = torch.cat((direction, xy), 1) if xy is not None else direction
        return self.direction(inputs)

    def project(self, dense, padded_hw, hw):
        # Use the same reference grid as the original DA head. Project before upsampling.
        small = self.compress(dense)
        f = F.interpolate(small, size=padded_hw, mode='bilinear', align_corners=True)
        return f[:, :, :hw[0], :hw[1]].permute(0, 2, 3, 1).contiguous()

    def _strip(self, z0, measurement, features, origin, sensor):
        z = z0[None, None].float()
        y = measurement[None, None].float()
        f = features.permute(2, 0, 1)[None]
        mean = F.avg_pool2d(z, 4, 4, ceil_mode=True)
        delta = z - _expand4(mean, z0.shape)
        if self.bank is not None:
            high, optical = self.bank(y)
        else:
            residual = y - _box15(y)
            high = residual * (_box15(residual.square()) + self.noise**2).rsqrt()
        inputs = [_pack4(high), _pack4(delta), F.avg_pool2d(f, 4, 4, ceil_mode=True), mean]
        if self.bank is not None:
            inputs.append(optical)
        xy = _cell_xy(z0.shape, origin, sensor, z.device) if self.use_xy else None
        if xy is not None:
            inputs.append(xy)
        context = self.context(torch.cat(inputs, dim=1))
        native = torch.cat((_expand4(context, z0.shape), f, z, delta, high), dim=1)
        result = z0 + self.correct(native)[0, 0].float()
        if self.bank is not None:
            result = result + _expand4(self._directional_residual(optical, xy), z0.shape)[0, 0].float()
        return result

    def forward(self, depth, frame, features, origin, sensor, rows, recompute):
        """Process halo-expanded strips. Each output row occurs exactly once."""
        h = depth.shape[0]
        step = rows or h
        chunks = []
        for start in range(0, h, step):
            end = min(start + step, h)
            top, bottom = max(start - self.halo, 0), min(h, end + self.halo)
            inputs = (depth[top:bottom], frame[top:bottom], features[top:bottom],
                      (origin[0] + top, origin[1]), sensor)
            if recompute and self.training and torch.is_grad_enabled():
                out = checkpoint(self._strip, *inputs, use_reentrant=False)
            else:
                out = self._strip(*inputs)
            chunks.append(out[start-top:end-top])
        return torch.cat(chunks)
