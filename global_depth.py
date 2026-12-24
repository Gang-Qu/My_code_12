"""Shared-weight full-ROI depth for native tiles. All distances are in metres."""
import math
from numbers import Real

import torch
from torch.nn import functional as F


def validate_global(c, *, training=False):
    for key in ('use_global_depth', 'report_tile_consistency'):
        if type(c.get(key, False)) is not bool:
            raise ValueError(f'{key} must be True or False')
    if not c.get('use_global_depth'):
        return
    if c.get('spatial_mode') != 'tiles' or c.get('depth_backend', 'da') not in ('da', 'psf_lite', 'psf_corr', 'psf_dpt'):
        raise ValueError("use_global_depth=True requires spatial_mode='tiles' and depth_backend='da', 'psf_lite', 'psf_corr' or 'psf_dpt'")
    size = c.get('global_max_side')
    if type(size) is not int or size < 14:
        raise ValueError('global_max_side must be an integer >= 14')
    grid = c.get('global_grid_hw')
    if (not isinstance(grid, (tuple, list)) or len(grid) != 2
            or any(type(n) is not int or n < 1 for n in grid)):
        raise ValueError('global_grid_hw requires [rows, columns] with two positive integers')
    for key in ('global_blend', 'global_loss_weight'):
        value = c.get(key)
        if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                or value < 0 or (key == 'global_blend' and value > 1)):
            raise ValueError(f'{key}={value!r}: require 0 <= global_blend <= 1 and global_loss_weight >= 0')
    if training and c['global_loss_weight'] == c['global_blend'] == 0:
        raise ValueError('use_global_depth=True requires global_loss_weight > 0 or global_blend > 0')


def global_hw(hw, max_side):
    """Preserve aspect ratio. DA padding is applied after coordinate generation."""
    scale = min(1., max_side / max(hw))
    return tuple(max(1, round(n * scale)) for n in hw)


def area_reduce(plane, size):
    return F.interpolate(plane[None, None].float(), size=size, mode='area')[0, 0]


def training_overview(y, gt, valid, max_side):
    """Pool the CPU input only once per frame. GT and coverage are loss targets only."""
    size = global_hw(y.shape, max_side)
    measurement = area_reduce(torch.from_numpy(y), size)
    mask = torch.from_numpy(valid)
    mass = area_reduce(torch.from_numpy(gt).masked_fill(~mask, 0.), size)
    coverage = area_reduce(mask, size)
    return measurement, mass, coverage


def coarse_loss(coarse, mass, coverage):
    # coverage * |pred - mass/coverage| without division in empty cells.
    return (coarse.float() * coverage - mass).abs().sum() / coverage.sum()


def sensor_coordinates(coarse_hw, frame_hw, origin_yx, device):
    """Low-resolution pixel centres in the zero-based, uncropped sensor frame."""
    axes = []
    for n, full, origin in zip(coarse_hw, frame_hw, origin_yx):
        i = torch.arange(n, device=device, dtype=torch.float32)
        axes.append((i + .5) * (full / n) - .5 + origin)
    return torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1).unsqueeze(0)


def sample_windows(coarse, frame_hw, origin_yx, starts_yx, tile_hw):
    """Sample only the active windows of the upsampled map, with no full-size GPU copy."""
    h, w = tile_hw
    fh, fw = frame_hw
    oy, ox = origin_yx
    offsets = [(y - oy, x - ox) for y, x in starts_yx]
    if any(y < 0 or x < 0 or y+h > fh or x+w > fw for y, x in offsets):
        raise ValueError(f'Tile origins {starts_yx} outside ROI {origin_yx}, frame_hw={frame_hw}')
    start = torch.as_tensor(offsets, dtype=torch.float32, device=coarse.device)
    y = start[:, 0, None, None] + torch.arange(h, device=coarse.device)[None, :, None]
    x = start[:, 1, None, None] + torch.arange(w, device=coarse.device)[None, None, :]
    grid = torch.stack(torch.broadcast_tensors((x+.5)*(2./fw)-1., (y+.5)*(2./fh)-1.), dim=-1)
    # One source plane for all windows. Stacking the grids avoids replicating it.
    values = F.grid_sample(coarse.float()[None, None], grid.reshape(1, -1, w, 2),
                           padding_mode='border', align_corners=False, mode='bilinear')
    return values.reshape(len(offsets), h, w)


def fuse_depth(local, coarse, frame_hw, origin_yx, starts_yx, c):
    """Keep the native residual and correct only the slowly varying offset."""
    blend = c['global_blend']
    if not blend:
        return local
    hw = local.shape[-2:]
    reference = sample_windows(coarse, frame_hw, origin_yx, starts_yx, hw)
    size = tuple(min(s, n) for s, n in zip(c['global_grid_hw'], hw))
    delta = (reference - local.float())[:, None]
    # Reduce separately along each axis. A single FP32 accumulator over an entire
    # 80k-pixel cell can introduce millimetre errors even for a constant offset.
    if size == (1, 1):
        offsets = delta.mean((-2, -1), keepdim=True)
    else:
        rows = F.adaptive_avg_pool2d(delta, (size[0], hw[1]))
        offsets = F.adaptive_avg_pool2d(rows, size)
    low = F.interpolate(offsets, size=hw, mode='bilinear', align_corners=False)
    # A large background offset must not drag a nearer object below zero metres.
    # Only the proposed correction is limited. Do not clamp to the GT range.
    candidate = (local.float() + low[:, 0]).relu()
    return torch.lerp(local.float(), candidate, blend)
