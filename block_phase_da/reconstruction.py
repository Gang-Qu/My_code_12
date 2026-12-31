"""Identical DA weights and encoder inputs. Only the location of the inverse permutation changes."""
from functools import partial
from itertools import product

import torch
from torch.utils.checkpoint import checkpoint

from data import model_input
from tile_inference import _axis_weights, tile_plan
from .geometry import BlockPhase
from .local_decode import blend_selected


def decode_plan(token_hw, c):
    units = {}
    for key, dest in [('decode_hw', 'tile_hw'), ('decode_overlap_hw', 'overlap_hw')]:
        pair = c[key]
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                any(type(i) is not int or i < 0 or i % 14 for i in pair)):
            raise ValueError(f'{key} must be two nonnegative multiples of 14, got {pair!r}')
        units[dest] = [i // 14 for i in pair]
    return tile_plan(token_hw, units)


def _encode(net, plan, ids, origin, sensor, y):
    part = plan.gather(y, ids)
    pos = None
    if net.coord_embed is not None:
        coords = plan.coords(ids, origin, y.device)
        scale = part.new_tensor([max(n - 1, 1) for n in sensor])
        xy = (2 * coords.float() / scale - 1).masked_fill(coords < 0, 0)
        pos = net.coord_embed(xy.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)
    da = net.da
    levels = da.pretrained.get_intermediate_layers(
        model_input(part), da.intermediate_layer_idx[da.encoder],
        return_class_token=True, coord_tokens=pos)
    return tuple(patches for patches, _ in levels)


def _decode(net, hw, *tokens):
    # The DA heads in this repository ignore CLS. A physical window has no single phase CLS.
    da = net.da
    out = da.depth_head([(x, None) for x in tokens], *hw).float()
    if da.max_depth is not None:
        out = out * da.max_depth
    z = out[:, 0]
    return net.calibration(z) if net.calibration is not None else z


def _maybe_recompute(enabled, fn, *args):
    if enabled and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def _phase_depth(net, plan, ids, origin, sensor, y):
    levels = _encode(net, plan, ids, origin, sensor, y)
    return _decode(net, tuple(n // 14 for n in plan.part_hw), *levels)


def _restore_levels(plan, chunks, device, indices=None):
    """Invert block packing. For local training gather only the selected physical tokens."""
    forward = plan.token_indices(plan.active, device).flatten()
    valid = forward >= 0
    th, tw = plan.token_hw
    inverse = forward.new_empty(th * tw)
    inverse[forward[valid]] = torch.arange(forward.numel(), device=device)[valid]
    if indices is not None:
        inverse = inverse.index_select(0, indices.flatten())
    return tuple(torch.cat(level, 0).flatten(0, 1).index_select(0, inverse)
                 for level in zip(*chunks))


def _window_indices(layout, device, window_ids=None):
    h, w = layout['tile_hw']
    stride = layout['padded_hw'][1]
    local = torch.arange(h, device=device)[:, None] * stride + torch.arange(w, device=device)
    starts = [y * stride + x for y, x in product(layout['starts_y'], layout['starts_x'])]
    if window_ids is not None:
        starts = [starts[i] for i in window_ids]
    offsets = torch.tensor(starts, device=device)
    return offsets[:, None] + local.reshape(1, -1)


def _blend(windows, layout):
    """Separable overlap-add for arbitrary last strides, including triple overlaps."""
    ys, xs = [[i * 14 for i in layout[k]] for k in ('starts_y', 'starts_x')]
    h, w = windows.shape[-2:]
    device = windows.device
    xweights = torch.stack(_axis_weights(xs, w, device))
    yweights = torch.stack(_axis_weights(ys, h, device))
    cols = (torch.tensor(xs, device=device)[:, None] + torch.arange(w, device=device)).flatten()
    rows = (torch.tensor(ys, device=device)[:, None] + torch.arange(h, device=device)).flatten()
    z = windows.reshape(len(ys), len(xs), h, w) * xweights[None, :, None, :]
    z = z.transpose(1, 2).flatten(2)
    z = z.new_zeros(len(ys), h, xs[-1] + w).index_add_(2, cols, z)
    z = (z * yweights[:, :, None]).flatten(0, 1)
    return z.new_zeros(ys[-1] + h, xs[-1] + w).index_add_(0, rows, z)


def _physical_depth(net, chunks, plan, c, recompute, train_windows):
    layout = decode_plan(plan.token_hw, c)
    device = chunks[0][0].device
    if train_windows is not None:
        total = len(layout['starts_y']) * len(layout['starts_x'])
        if (not train_windows or len(set(train_windows)) != len(train_windows)
                or min(train_windows) < 0 or max(train_windows) >= total):
            raise ValueError(f'Expected unique training windows in [0, {total}), got {train_windows!r}')
        if len(train_windows) == total:
            train_windows = None
    indices = _window_indices(layout, device, train_windows)
    n, t = indices.shape
    # Compose the inverse permutation and DPT gather before touching the wide feature tensors.
    windows = [x.reshape(n, t, -1) for x in _restore_levels(plan, chunks, device, indices)]
    chunks.clear()
    chunk = c['decode_micro_batch']
    decode = partial(_decode, net, layout['tile_hw'])
    parts = [_maybe_recompute(recompute, decode, *group)
             for group in zip(*(x.split(chunk) for x in windows))]
    if train_windows is not None:
        return blend_selected(torch.cat(parts), layout, train_windows, indices, plan.hw)
    z = _blend(torch.cat(parts), layout)
    return z[:plan.hw[0], :plan.hw[1]], None


def forward_stages(net, y, origin, sensor, c, stages, *, train_windows=None):
    """All phases are always encoded. Only an explicit Stage 2 training call may decode a subset."""
    stages = set(stages)
    if not stages or not stages <= {1, 2}:
        raise ValueError(f'Expected a nonempty subset of [1, 2], got {stages}')
    if train_windows is not None and (not net.training or stages != {2}):
        raise ValueError('train_windows is restricted to Stage 2 training')
    if getattr(net.da.depth_head, 'use_clstoken', False):
        raise ValueError('This experiment requires the original DA use_clstoken=False head')
    plan = BlockPhase(y.shape, c['block_hw'], c['grid_xy'], grouped=c.get('grouped_sampling', False))
    if len(sensor) != 2 or len(origin) != 2 or any(
            o < 0 or o + n > s for o, n, s in zip(origin, plan.hw, sensor)):
        raise ValueError(f'ROI origin_yx={origin}, hw={plan.hw} exceeds sensor_hw={sensor}')
    step = c['phase_micro_batch']
    recompute = c['checkpoint_activations'] and net.training
    packed_hw = tuple(n // 14 for n in plan.part_hw)
    chunks, depths, result = [], {}, {}
    for i in range(0, len(plan.active), step):
        ids = plan.active[i:i+step]
        args = (net, plan, ids, origin, sensor)
        if 2 not in stages and not (recompute and net.freeze_encoder):
            z = _maybe_recompute(recompute, partial(_phase_depth, *args), y)
        else:
            # With a frozen encoder retain its four maps and recompute only DPT on backward.
            levels = _maybe_recompute(recompute and not net.freeze_encoder, partial(_encode, *args), y)
            if 2 in stages:
                chunks.append(levels)
            if 1 in stages:
                z = _maybe_recompute(recompute, partial(_decode, net, packed_hw), *levels)
        if 1 in stages:
            depths.update(zip(ids, z.unbind(0)))
    if 1 in stages:
        blank = y.new_zeros(plan.part_hw)
        result[1] = plan.restore(torch.stack([depths.get(i, blank) for i in range(plan.count)]))
        depths.clear()
    if 2 in stages:
        result[2], coverage = _physical_depth(net, chunks, plan, c, recompute, train_windows)
        if coverage is not None:
            result['train_coverage'] = coverage
    return result


def predict_tensor(net, frame, c, device, stages, *, train_windows=None):
    y = torch.as_tensor(frame['y'], device=device, dtype=torch.float32)
    amp = y.is_cuda and c['precision'] != 'float32'
    with torch.autocast(y.device.type, enabled=amp, dtype=getattr(torch, c['precision']) if amp else None):
        return forward_stages(net, y, frame['origin_yx'], frame['sensor_hw'], c, stages,
                              train_windows=train_windows)


@torch.no_grad()
def predict_stages(net, frame, c, device, stages):
    net.eval()
    outputs = predict_tensor(net, frame, c, device, stages)
    return {stage: z.cpu().numpy() for stage, z in outputs.items()}
