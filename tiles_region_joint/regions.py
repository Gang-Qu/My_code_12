"""Training-only consistency of mean metric errors across a shared GT surface."""
from numbers import Real

import cv2
import numpy as np
import torch
import torch.nn.functional as F


DEFAULTS = dict(region_jump_m=.15, region_min_side_px=64, region_min_overlap_px=16)


def validate(c):
    cfg = {**DEFAULTS, **c}
    jump = cfg['region_jump_m']
    if isinstance(jump, bool) or not isinstance(jump, Real) or not 0 < jump < np.inf:
        raise ValueError('region_jump_m must be positive and finite, in metres')
    for key in ('region_min_side_px', 'region_min_overlap_px'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')


def _components(z, ok, jump):
    """Subdivide each grid edge once so connectivity can depend on its depth gap."""
    h, w = z.shape
    graph = np.zeros((2*h-1, 2*w-1), np.uint8)
    graph[::2, ::2] = ok
    graph[1::2, ::2] = ok[1:] & ok[:-1] & (np.abs(z[1:]-z[:-1]) <= jump)
    graph[::2, 1::2] = ok[:,1:] & ok[:,:-1] & (np.abs(z[:,1:]-z[:,:-1]) <= jump)
    count, labels = cv2.connectedComponents(graph, connectivity=4)
    return count, labels[::2, ::2].copy()


def _pair(gt, valid, origins, c):
    """Use the intersection as evidence for connectivity, never to score either side."""
    h, w = gt.shape[1:]
    pos = origins - origins.min(axis=0)
    dy, dx = map(int, pos.max(axis=0))
    if dy >= h or dx >= w or (dy == 0 and dx == 0):
        return None
    windows = [(slice(y, y+h), slice(x, x+w)) for y, x in pos]
    shared = np.s_[dy:h, dx:w]
    overlap = [(slice(dy-y, h-y), slice(dx-x, w-x)) for y, x in pos]
    ok = valid & np.isfinite(gt) & (gt > 0)
    both = ok[0][overlap[0]] & ok[1][overlap[1]]
    if np.count_nonzero(both) < c['region_min_overlap_px']:
        return None
    if not np.allclose(gt[0][overlap[0]][both], gt[1][overlap[1]][both], rtol=0., atol=1.e-5):
        raise ValueError(f'Overlapping GT differs at identical sensor pixels for starts_yx='
                         f'{origins.tolist()}. Check frame identity, crop offsets and augmentation.')
    depth = np.zeros((h+dy, w+dx), np.result_type(gt.dtype, np.float32))
    usable = np.zeros(depth.shape, bool)
    for k, roi in enumerate(windows):
        depth[roi], usable[roi] = gt[k], ok[k]
    usable[shared] = both
    depth[~usable] = 0.
    count, labels = _components(depth, usable, c['region_jump_m'])
    common = np.bincount(labels[shared].ravel(), minlength=count)
    labels[shared] = 0
    area = np.stack([np.bincount(labels[roi].ravel(), minlength=count) for roi in windows])
    eligible = (common >= c['region_min_overlap_px']) & (area.min(axis=0) >= c['region_min_side_px'])
    eligible[0] = False
    n = int(eligible.sum())
    if not n:
        return None
    lookup = np.zeros(count, np.int32)
    lookup[eligible] = np.arange(1, n+1, dtype=np.int32)
    return np.stack([lookup[labels[roi]] for roi in windows]), area[:, eligible]


def _bias(pred, gt, labels, counts, dtype):
    """Split each segment over lanes to limit FP32 reduction error and GPU contention."""
    n = counts.shape[1]
    ids = torch.as_tensor(labels, dtype=torch.long, device=pred.device).flatten(1)
    # Discard invalid samples before subtraction, including NaN/Inf GT.
    target = torch.as_tensor(np.where(labels != 0, gt, 0), dtype=dtype, device=pred.device)
    residual = (pred.to(dtype) - target).flatten(1).masked_fill(ids == 0, 0.)
    lanes = max(1, min(128, ids.shape[1] // (n+1)))
    tail = -ids.shape[1] % lanes
    if tail:
        ids, residual = F.pad(ids, (0,tail)), F.pad(residual, (0,tail))
    sums = residual.new_zeros((2,n+1,lanes))
    sums.scatter_add_(1, ids.view(2,-1,lanes), residual.reshape(2,-1,lanes))
    means = sums[:,1:].sum(-1) / torch.as_tensor(counts, dtype=dtype, device=pred.device)
    return (means[0]-means[1]).abs().sum()


def region_loss(pred, gt, valid, starts_yx, c):
    """Return mean absolute inter-tile residual difference (m) and support counts.

    Pair consecutive windows of the same frame. Inputs: torch [B,H,W] predictions,
    NumPy GT in metres and bool masks on the same grid, absolute zero-based YX
    origins. A smooth slope may span many metres if each local step stays small.
    Only training labels determine the masks. No region extraction at inference.
    """
    validate(c)
    cfg = {**DEFAULTS, **c}
    if pred.ndim != 3 or not pred.is_floating_point() or pred.shape != gt.shape or valid.shape != gt.shape:
        raise ValueError('region_loss requires matching [B,H,W] floating depth predictions, GT and masks')
    if valid.dtype != np.bool_:
        raise ValueError('region_loss requires a boolean validity mask')
    origins = np.asarray(starts_yx)
    if origins.shape != (len(pred),2) or origins.dtype.kind not in 'iu' or (origins < 0).any():
        raise ValueError('starts_yx must contain a nonnegative integer (y,x) per window')
    dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
    total = pred[:0].sum(dtype=dtype)
    stats = dict(regions=0, region_pairs=0, region_pixels=0)
    for i in range(0, len(pred)-1, 2):
        sl = slice(i, i+2)
        result = _pair(gt[sl], valid[sl], origins[sl].astype(np.int64), cfg)
        if result is None:
            continue
        labels, counts = result
        total = total + _bias(pred[sl], gt[sl], labels, counts, dtype)
        stats['regions'] += counts.shape[1]
        stats['region_pairs'] += 1
        stats['region_pixels'] += int(counts.sum())
    return total / max(1, stats['regions']), stats
