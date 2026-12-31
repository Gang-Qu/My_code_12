"""Identical DA weights and encoder inputs. Only the location of the inverse permutation changes."""
from functools import partial
from itertools import product

import torch
from torch.utils.checkpoint import checkpoint

from data import model_input
from tile_inference import _axis_weights, tile_plan
from .geometry import BlockPhase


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
    out = da.depth_head([(x, None) for x in tokens], *hw)
    if da.max_depth is not None:
        out = out * da.max_depth
    z = out[:, 0].float()
    return net.calibration(z) if net.calibration is not None else z


def _maybe_recompute(enabled, fn, *args):
    if enabled and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def _phase_depth(net, plan, ids, origin, sensor, y):
    levels = _encode(net, plan, ids, origin, sensor, y)
    return _decode(net, tuple(n // 14 for n in plan.part_hw), *levels)


def _restore_levels(plan, chunks, device):
    """Map the 4 levels from packed row order to physical row order, ignoring only full pad tokens."""
    forward = plan.token_indices(plan.active, device).flatten()
    valid = forward >= 0
    th, tw = plan.token_hw
    inverse = forward.new_empty(th * tw)
    inverse[forward[valid]] = torch.arange(forward.numel(), device=device)[valid]
    return tuple(torch.cat(level, 0).flatten(0, 1).index_select(0, inverse)
                 for level in zip(*chunks))


def _window_indices(layout, device):
    h, w = layout['tile_hw']
    stride = layout['padded_hw'][1]
    local = torch.arange(h, device=device)[:, None] * stride + torch.arange(w, device=device)
    offsets = torch.tensor([y * stride + x for y, x in product(layout['starts_y'], layout['starts_x'])],
                           device=device)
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


def _physical_depth(net, levels, plan, c, recompute):
    layout = decode_plan(plan.token_hw, c)
    indices = _window_indices(layout, levels[0].device)
    n, t = indices.shape
    # One gather per level, not a full-size autograd slice backward per window.
    windows = [x.index_select(0, indices.flatten()).reshape(n, t, -1) for x in levels]
    chunk = c['decode_micro_batch']
    decode = partial(_decode, net, layout['tile_hw'])
    parts = [_maybe_recompute(recompute, decode, *group)
             for group in zip(*(x.split(chunk) for x in windows))]
    z = _blend(torch.cat(parts), layout)
    return z[:plan.hw[0], :plan.hw[1]]


def forward_stages(net, y, origin, sensor, c, stages):
    """Differentiable full-ROI forward; one encoder pass per phase even in a paired comparison."""
    stages = set(stages)
    if not stages or not stages <= {1, 2}:
        raise ValueError(f'Expected a nonempty subset of [1, 2], got {stages}')
    if getattr(net.da.depth_head, 'use_clstoken', False):
        raise ValueError('This experiment requires the original DA use_clstoken=False head')
    plan = BlockPhase(y.shape, c['block_hw'], c['grid_xy'])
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
        levels = _restore_levels(plan, chunks, y.device)
        chunks.clear()
        result[2] = _physical_depth(net, levels, plan, c, recompute)
    return result


def predict_tensor(net, frame, c, device, stages):
    y = torch.as_tensor(frame['y'], device=device, dtype=torch.float32)
    amp = y.is_cuda and c['precision'] != 'float32'
    with torch.autocast(y.device.type, enabled=amp, dtype=getattr(torch, c['precision']) if amp else None):
        return forward_stages(net, y, frame['origin_yx'], frame['sensor_hw'], c, stages)


@torch.no_grad()
def predict_stages(net, frame, c, device, stages):
    net.eval()
    outputs = predict_tensor(net, frame, c, device, stages)
    return {stage: z.cpu().numpy() for stage, z in outputs.items()}
