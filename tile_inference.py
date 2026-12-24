"""Native-pitch sliding windows with absolute sensor coordinates and FP32 fusion."""
from itertools import islice, product
import math
from numbers import Integral

import torch
from global_depth import area_reduce, fuse_depth, global_hw
from tile_bias import TileBias, validate_tile_bias
from tile_consistency import TileConsistency


def _pair(value, name, minimum):
    if (not isinstance(value, (list, tuple)) or len(value) != 2 or
            any(isinstance(n, bool) or not isinstance(n, Integral) or n < minimum for n in value)):
        raise ValueError(f'{name}={value!r}: expected two integers >= {minimum}')
    return tuple(map(int, value))


def tile_plan(hw, c):
    """Keep windows inside the frame, moving the last window up/left if needed."""
    size = _pair(hw, 'frame_hw', 1)
    tile = _pair(c.get('tile_hw'), 'tile_hw', 1)
    overlap = _pair(c.get('overlap_hw'), 'overlap_hw', 0)
    if any(o >= t for o, t in zip(overlap, tile)):
        raise ValueError(f'overlap_hw={overlap} must be smaller than tile_hw={tile} on both axes')
    tile = [min(n, t) for n, t in zip(size, tile)]
    overlap = [o if n > t else 0 for n, t, o in zip(size, tile, overlap)]
    stride = [t-o for t, o in zip(tile, overlap)]
    starts = []
    for n, t, s in zip(size, tile, stride):
        # The final overlap can exceed the requested minimum. The absolute
        # position of every input pixel remains valid even for sensor crops.
        axis = [*range(0, n-t, s), n-t]
        if len(axis) > 2 and 2 * (axis[-1] - axis[-2]) < s:
            # Avoid two nearly identical end windows for a tiny remainder.
            axis[-2] = (axis[-1] + axis[-3]) // 2
        starts.append(axis)
    return dict(tile_hw=tile, overlap_hw=overlap, stride_hw=stride,
                grid_hw=[len(a) for a in starts], padded_hw=list(size),
                last_overlap_hw=[a[-2]+t-a[-1] if len(a) > 1 else 0 for a, t in zip(starts, tile)],
                starts_y=starts[0], starts_x=starts[1])


def _axis_weights(starts, width, device):
    """Half-sample cosine ramps at internal seams. Leave outside edges at one."""
    weights = [torch.ones(width, device=device, dtype=torch.float32) for _ in starts]
    ramps = {}
    for i in range(1, len(starts)):
        overlap = starts[i-1] + width - starts[i]
        if not overlap:
            continue
        if overlap not in ramps:
            x = torch.arange(overlap, device=device, dtype=torch.float32)
            ramps[overlap] = torch.sin((x + .5) * (math.pi / (2 * overlap))).square()
        ramp = ramps[overlap]
        weights[i-1][-overlap:].mul_(ramp.flip(0))
        weights[i][:overlap].mul_(ramp)

    # Normalize even when three or more windows meet. A Cartesian grid has a
    # separable weight sum, so there is no need for a second full-frame tensor.
    total = weights[0].new_zeros(starts[-1] + width)
    for start, weight in zip(starts, weights):
        total[start:start+width].add_(weight)
    for start, weight in zip(starts, weights):
        weight.div_(total[start:start+width])
    return weights


@torch.no_grad()
def tiled_predict(net, frame, c, sensor_origin_yx, sensor_hw, *, diagnostics=None):
    """Stream native tiles into an output at the input resolution, on the same device."""
    if frame.ndim != 2 or not frame.is_floating_point():
        raise ValueError('frame must be a floating-point [H,W] measurement')
    plan = tile_plan(frame.shape, c)
    validate_tile_bias(c)
    bias = TileBias(plan, c) if c.get('tile_bias_strength', 0.) else None
    origin = _pair(sensor_origin_yx, 'sensor_origin_yx', 0)
    sensor = _pair(sensor_hw, 'sensor_hw', 1)
    if any(a+n > s for a, n, s in zip(origin, frame.shape, sensor)):
        raise ValueError(f'sensor_origin_yx={origin} and frame_hw={tuple(frame.shape)} exceed sensor_hw={sensor}')
    batch = c.get('inference_batch_size', 1)
    if type(batch) is not int or batch < 1:
        raise ValueError('inference_batch_size must be a positive integer')
    th, tw = plan['tile_hw']
    ys, xs = plan['starts_y'], plan['starts_x']
    wy = _axis_weights(ys, th, frame.device)
    wx = _axis_weights(xs, tw, frame.device)
    output = frame.new_zeros(frame.shape, dtype=torch.float32)
    coarse = None
    if c.get('use_global_depth') and c['global_blend'] > 0:
        overview = area_reduce(frame, global_hw(frame.shape, c['global_max_side']))
        coarse = net.forward_global(overview, frame.shape, origin, sensor)
    tracker = TileConsistency(plan) if diagnostics is not None else None
    windows = product(range(len(ys)), range(len(xs)))
    while indices := list(islice(windows, batch)):
        regions = [(slice(ys[i], ys[i]+th), slice(xs[j], xs[j]+tw)) for i, j in indices]
        origins = [(origin[0]+ys[i], origin[1]+xs[j]) for i, j in indices]
        parts = torch.stack([frame[roi] for roi in regions])
        local = net.forward_tiles(parts, origins, sensor)
        if local.shape != parts.shape:
            raise ValueError(f'forward_tiles output {tuple(local.shape)} must match input {tuple(parts.shape)}')
        depth = local if coarse is None else fuse_depth(local, coarse, frame.shape, origin, origins, c)
        for (i, j), roi, initial, value in zip(indices, regions, local, depth):
            if tracker is not None:
                tracker.update(i, j, initial, value)
            if bias is not None:
                bias.update(i, j, value)
            output[roi].addcmul_(value.float(), wy[i][:, None] * wx[j][None, :])
    fit = bias.apply(output, wy, wx) if bias is not None else None
    if not torch.isfinite(output).all():
        raise FloatingPointError('Nonfinite depth in tile reconstruction')
    if tracker is not None:
        diagnostics['tile_consistency'] = tracker.result()
        if fit is not None:
            diagnostics['tile_consistency']['bias_fit'] = fit
    return output
