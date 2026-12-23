"""Auxiliary supervision for metric PSF depth. All losses are unweighted."""
import math
from numbers import Real

import torch
import torch.nn.functional as F


def validate_corr_losses(c):
    for key, value in (('depth_min', c.get('depth_min')), ('depth_max', c.get('depth_max')),
                       ('psf_flat_threshold_m', c.get('psf_flat_threshold_m', .02)),
                       ('psf_flat_weight', c.get('psf_flat_weight', .3)),
                       ('psf_multiscale_weight', c.get('psf_multiscale_weight', .25)),
                       ('psf_bin_weight', c.get('psf_bin_weight', .1)),
                       ('psf_texture_weight', c.get('psf_texture_weight', 0.))):
        if (not isinstance(value, Real) or isinstance(value, bool)
                or not math.isfinite(value) or value < 0):
            raise ValueError(f'{key}={value!r} must be finite and nonnegative')
    if not 0 < c['depth_min'] < c['depth_max']:
        raise ValueError('PSF supervision requires 0 < depth_min < depth_max in metres')


def _check_maps(a, b, valid):
    if a.ndim != 3 or a.shape != b.shape or valid.shape != a.shape or valid.dtype != torch.bool:
        raise ValueError('Expected equal [B,H,W] maps and a boolean valid mask')


def texture_consistency(pred_a, pred_b, valid):
    """Compare registered renderings with the same depth. Both receive gradients."""
    _check_maps(pred_a, pred_b, valid)
    a = torch.where(valid, pred_a.float(), 0.)
    b = torch.where(valid, pred_b.float(), 0.)
    return (a - b).abs().sum() / valid.sum().clamp_min(1)


def _flat_l1(pred, gt, valid, threshold):
    # A pair is flat only when the two local 3x3 GT neighbourhoods are flat.
    # Mask missing samples before extrema. Padding never contributes a zero depth.
    def maximum(z):
        return F.max_pool2d(z.masked_fill(~valid, -torch.inf)[:, None], 3, 1, 1)[:, 0]

    flat = valid & ((maximum(gt) + maximum(-gt)) <= threshold)
    residual = torch.where(valid, pred, 0.) - gt
    hx = flat[:, :, 1:] & flat[:, :, :-1]
    hy = flat[:, 1:, :] & flat[:, :-1, :]
    # Compare gradients, so a shallow slope is supervised against its true value.
    err_x = torch.diff(residual, dim=2).abs().masked_fill(~hx, 0.).sum()
    err_y = torch.diff(residual, dim=1).abs().masked_fill(~hy, 0.).sum()
    return (err_x + err_y) / (hx.sum() + hy.sum()).clamp_min(1)


def _cells(x):
    """Pack 4x4 cells as 16 channels, with zero coverage beyond the ROI."""
    h, w = x.shape[-2:]
    if h % 4 or w % 4:
        x = F.pad(x, (0, -w % 4, 0, -h % 4))
    return F.pixel_unshuffle(x[:, None], 4)


def corr_losses(pred, gt, valid, aux, c):
    """Flat-region gradient MAE, two-scale coarse MAE and soft depth-bin CE.

    Each valid pixel votes for its two closest bracketing depth centres at its
    4x4 cell. Mixed-depth cells keep both modes. Targets never have K channels
    at native resolution. The two L1 terms are in metres, CE is in nats.
    """
    validate_corr_losses(c)
    _check_maps(pred, gt, valid)
    coarse, logits = aux['coarse_m'], aux['logits']
    b, h, w = pred.shape
    size = ((h+3)//4, (w+3)//4)
    if (coarse.shape != (b, *size) or logits.ndim != 4 or logits.shape[0] != b
            or logits.shape[1] < 2 or logits.shape[-2:] != size):
        raise ValueError(f'Expected coarse_m [{b},{size[0]},{size[1]}] and logits '
                         f'[{b},K,{size[0]},{size[1]}] for K >= 2')

    lo, hi = c['depth_min'], c['depth_max']
    gt = gt.float()
    valid = valid & torch.isfinite(gt) & (gt >= lo) & (gt <= hi)
    gt = torch.where(valid, gt, 0.)
    flat = _flat_l1(pred.float(), gt, valid, c.get('psf_flat_threshold_m', .02))

    z, weight = _cells(gt), _cells(valid.float())
    count = weight.sum(dim=1)
    covered = count > 0
    total = count.sum().clamp_min(1)
    # Sum pooling the signed mass error gives the valid-pixel-weighted error
    # between mean depths, including partial cells at the image edges.
    error4 = torch.where(covered, coarse.float(), 0.) * count - z.sum(dim=1)
    error16 = F.avg_pool2d(error4[:, None], 4, 4, ceil_mode=True, divisor_override=1)
    multiscale = .5 * (error4.abs().sum() + error16.abs().sum()) / total

    k = logits.shape[1]
    position = ((z - lo) / (hi - lo)).clamp_(0., 1.) * (k - 1)
    left = position.long()
    right = (left + 1).clamp_max_(k - 1)
    fraction = position - left
    scores = logits.float().masked_fill(~covered[:, None], 0.)
    mass = torch.zeros_like(scores)
    mass.scatter_add_(1, left, weight * (1. - fraction))
    mass.scatter_add_(1, right, weight * fraction)
    ce = -(mass * F.log_softmax(scores, dim=1)).sum() / total
    return dict(flat_l1=flat, multiscale_l1=multiscale, bin_ce=ce)
