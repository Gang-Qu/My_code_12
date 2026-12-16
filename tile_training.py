"""Native-resolution crop batches and consistency on shared sensor pixels."""
from numbers import Real

import numpy as np
import torch

from tile_inference import tile_plan


def validate_training_windows(c):
    for name, value in (('batch_size', c['batch_size']),
                        ('train_batches_per_frame', c.get('train_batches_per_frame', 1))):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer, got {value!r}')
    if type(c['seed']) is not int or c['seed'] < 0:
        raise ValueError('seed must be a nonnegative integer')
    weight = c.get('overlap_loss_weight', .05)
    boundary = c.get('tile_boundary_probability', .25)
    for name, value in (('overlap_loss_weight', weight), ('tile_boundary_probability', boundary)):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative, got {value!r}')
    if boundary > 1:
        raise ValueError('tile_boundary_probability must be in [0,1]')
    if weight > 0:
        if c['batch_size'] % 2:
            raise ValueError('overlap_loss_weight > 0 requires an even batch_size >= 2 for pairs. '
                             'Use overlap_loss_weight=0 for independent crops.')
        if not any(c['overlap_hw']):
            raise ValueError('overlap_loss_weight > 0 requires nonzero overlap_hw on at least one axis')


def _axis_start(rng, limit, band, boundary):
    # Divide the legal integer origins into thirds. Include the extreme pixels
    # frequently enough that training also sees the physical sensor boundary.
    if limit < 2:
        return min(limit, band) if band != 1 else int(rng.integers(limit + 1))
    if band != 1 and rng.random() < boundary:
        return 0 if band == 0 else limit
    return int(rng.integers(band * (limit + 1) // 3, (band + 1) * (limit + 1) // 3))


def _partner(rng, valid, origin, plan):
    """Prefer a full stride, shortening it when constrained by the frame."""
    h, w = plan['tile_hw']
    y, x = origin
    candidates = []
    for axis in range(2):
        if not plan['overlap_hw'][axis]:
            continue
        stride = plan['stride_hw'][axis]
        limit = valid.shape[axis] - plan['tile_hw'][axis]
        for sign in (-1, 1):
            p = list(origin)
            p[axis] = max(0, min(limit, origin[axis] + sign * stride))
            shift = abs(p[axis] - origin[axis])
            if shift:
                candidates.append((shift < stride, rng.random(), tuple(p)))
    for _, _, (r, s) in sorted(candidates):
        if valid[max(y, r):min(y, r)+h, max(x, s):min(x, s)+w].any():
            return r, s
    return None


def training_windows(valid, c, epoch, frame_index):
    """Yield optimizer batches of ROI-relative, zero-based (row, column) starts.

    Anchors cycle through the nine shuffled strata across epochs, frames, and
    crops. Pairs are consecutive. If no usable neighbor exists the last crop
    remains supervised on its own and contributes no consistency loss.
    """
    if valid.ndim != 2 or valid.dtype != np.bool_:
        raise ValueError('training_windows expects a boolean [H,W] validity mask')
    plan = tile_plan(valid.shape, c)
    validate_training_windows(c)
    h, w = plan['tile_hw']
    dy, dx = valid.shape[0] - h, valid.shape[1] - w
    paired = c.get('overlap_loss_weight', .05) > 0
    boundary = c.get('tile_boundary_probability', .25)
    strata = np.random.default_rng(c['seed']).permutation(9)
    rng = np.random.default_rng([c['seed'], epoch, frame_index])
    slot = epoch + frame_index
    valid_rows = None
    for _ in range(c.get('train_batches_per_frame', 1)):
        batch = []
        while len(batch) < c['batch_size']:
            for attempt in range(9):
                row, col = divmod(int(strata[(slot + attempt) % 9]), 3)
                y = _axis_start(rng, dy, row, boundary)
                x = _axis_start(rng, dx, col, boundary)
                if valid[y:y+h, x:x+w].any():
                    break
            else:
                # Sparse masks: pick one supervised pixel without materializing
                # an H*W list of valid coordinates or resampling indefinitely.
                if valid_rows is None:
                    valid_rows = np.flatnonzero(valid.any(axis=1))
                if not len(valid_rows):
                    return
                r = int(rng.choice(valid_rows))
                s = int(rng.choice(np.flatnonzero(valid[r])))
                y, x = min(dy, max(0, r - h//2)), min(dx, max(0, s - w//2))
            slot += 1
            batch.append((y, x))
            if not (dy or dx):
                break
            if paired:
                neighbor = _partner(rng, valid, (y, x), plan)
                if neighbor is None:
                    break
                batch.append(neighbor)
        yield batch


def overlap_loss(pred, valid, origins_yx):
    """Pixel-weighted L1 in metres between consecutive overlapping views."""
    if pred.ndim != 3 or valid.shape != pred.shape or len(origins_yx) != len(pred):
        raise ValueError('overlap_loss requires matching [B,H,W] predictions and masks and B origins')
    if valid.dtype != torch.bool:
        raise ValueError('overlap_loss valid mask must have dtype bool')
    _, h, w = pred.shape
    dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
    total = pred[:0].sum(dtype=dtype)  # keep a differentiable zero for singleton batches
    count = valid.new_zeros((), dtype=torch.long)
    for i in range(0, len(pred) - 1, 2):
        y, x = origins_yx[i]
        r, s = origins_yx[i+1]
        dh, dw = h - abs(r-y), w - abs(s-x)
        if dh <= 0 or dw <= 0:
            continue
        a, b = max(0, r-y), max(0, s-x)
        u, v = max(0, y-r), max(0, x-s)
        left = (i, slice(a, a+dh), slice(b, b+dw))
        right = (i+1, slice(u, u+dh), slice(v, v+dw))
        both = valid[left] & valid[right]
        difference = pred[left].to(dtype) - pred[right].to(dtype)
        total = total + difference.masked_fill(~both, 0).abs().sum()
        count = count + both.sum()
    return total / count.clamp_min(1)
