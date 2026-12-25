"""Slide the *interior window lattice*, never the input or the sensor coordinates."""
from itertools import islice, product
from pathlib import Path
import warnings

import numpy as np
import torch

if __package__:
    from .adapter import SETTINGS, inference_model, inference_options, tiled
else:
    from adapter import SETTINGS, inference_model, inference_options, tiled

from global_depth import area_reduce, fuse_depth, global_hw
from tile_bias import TileBias
from tile_consistency import TileConsistency
from tile_inference import _axis_weights, _pair, tile_plan


def shifted_plan(hw, c, shift_yx):
    """Keep edge windows and minimum coverage. Coordinates are zero-based ROI offsets.

    A zero component keeps the production starts, including its tail adjustment.
    On a moved axis the regular starts are shift + k*stride, plus both edge
    anchors. The two edge gaps may shrink, so a shift can add an extra window.
    """
    plan = tile_plan(hw, c)
    axes = [plan['starts_y'], plan['starts_x']]
    stride = plan['stride_hw']
    half = isinstance(shift_yx, str) and shift_yx == 'half'
    if half:
        shift_yx = [min(s//2, axis[-1]//2) for axis, s in zip(axes, stride)]
    shift = _pair(shift_yx, 'shift_yx', 0)
    changed = [False, False]
    for i, (d, s, starts) in enumerate(zip(shift, stride, axes)):
        if not d or len(starts) == 1:
            continue
        if d >= s:
            raise ValueError(f'shift_yx={shift} must be smaller than stride_hw={stride} on each axis')
        end = starts[-1]
        if d < end:
            axes[i] = [0, *range(d, end, s), end]
            changed[i] = axes[i] != starts
    if (half or any(shift)) and not any(changed):
        raise ValueError(f'No interior window moves for shift_yx={shift}, frame_hw={hw}, '
                         f'tile_hw={plan["tile_hw"]}. Use a larger frame or another shift.')
    pitch = {'da': 14, 'psf_dpt': 32, 'psf_lite': 16, 'psf_corr': 16}.get(c.get('depth_backend', 'da'))
    aligned = None if pitch is None else all(d % pitch == 0 for d in shift)
    if aligned is False:
        warnings.warn(f'shift_yx={shift} changes the {pitch}-pixel encoder sampling phase as well '
                      'as the window context. Test a multiple of this pitch separately.', stacklevel=2)
    plan.update(starts_y=axes[0], starts_x=axes[1], shift_yx=list(shift), changed_yx=changed,
                grid_hw=[len(axis) for axis in axes], patch_pitch_px=pitch, shift_preserves_pitch=aligned,
                last_overlap_hw=[a[-2]+t-a[-1] if len(a)>1 else 0
                                 for a, t in zip(axes, plan['tile_hw'])])
    return plan


def _render(net, frame, c, origin, sensor, plan):
    """Follow tiled_predict with an explicit plan. No replacement of module globals."""
    th, tw = plan['tile_hw']
    ys, xs = plan['starts_y'], plan['starts_x']
    wy = _axis_weights(ys, th, frame.device)
    wx = _axis_weights(xs, tw, frame.device)
    output = frame.new_zeros(frame.shape, dtype=torch.float32)
    coarse = None
    if c.get('use_global_depth') and c['global_blend'] > 0:
        overview = area_reduce(frame, global_hw(frame.shape, c['global_max_side']))
        coarse = net.forward_global(overview, frame.shape, origin, sensor)
    tracker = TileConsistency(plan)
    bias = TileBias(plan, c) if c.get('tile_bias_strength', 0.) else None
    means = []
    windows = product(range(len(ys)), range(len(xs)))
    while indices := list(islice(windows, c['inference_batch_size'])):
        regions = [(slice(ys[i], ys[i]+th), slice(xs[j], xs[j]+tw)) for i, j in indices]
        origins = [(origin[0]+ys[i], origin[1]+xs[j]) for i, j in indices]
        parts = torch.stack([frame[roi] for roi in regions])
        local = net.forward_tiles(parts, origins, sensor)
        if local.shape != parts.shape:
            raise ValueError(f'forward_tiles output {local.shape} differs from input {parts.shape}')
        depth = local if coarse is None else fuse_depth(local, coarse, frame.shape, origin, origins, c)
        means.append(torch.stack([z.float().mean((-2, -1)) for z in (local, depth)], dim=1))
        for (i, j), roi, raw, value in zip(indices, regions, local, depth):
            tracker.update(i, j, raw, value)
            if bias is not None:
                bias.update(i, j, value)
            output[roi].addcmul_(value.float(), wy[i][:, None] * wx[j][None, :])
    consistency = tracker.result()
    if bias is not None:
        consistency['bias_fit'] = bias.apply(output, wy, wx)
    if not torch.isfinite(output).all():
        raise FloatingPointError('Nonfinite depth in tile reconstruction')
    # Means include all input pixels, before optional bias fitting and cosine blending.
    grid = torch.cat(means).T.reshape(2, len(ys), len(xs)).tolist()
    return output, dict(tile_consistency=consistency, tile_means_m=dict(local=grid[0], corrected=grid[1]))


def load_tiles(checkpoint, device, options, report_path):
    """Load one frozen tiles checkpoint. Input is an already linearized float32 HxW plane."""
    report = Path(report_path)
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(f'Missing My_code_12 training checkpoint: {checkpoint!r}')
    if report.resolve() == Path(checkpoint).resolve():
        raise ValueError('Weight report path must differ from the checkpoint')
    device = torch.device(device)
    batch = options.get('inference_batch_size', 1)
    precision = options.get('inference_precision', 'float32')
    if type(batch) is not int or batch < 1:
        raise ValueError('inference_batch_size must be a positive integer')
    if precision not in ('float32', 'float16', 'bfloat16'):
        raise ValueError('inference_precision must be float32, float16 or bfloat16')
    if device.type != 'cuda' and precision != 'float32':
        raise ValueError('Use inference_precision=float32 on non-CUDA devices')
    if precision == 'bfloat16':
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError('CUDA device lacks bfloat16 support')
    cfg = dict(inference_options(SETTINGS), device=device, inference_checkpoint=str(checkpoint),
               strict_inference_weights=True, inference_geometry='checkpoint', report_tile_consistency=True,
               inference_batch_size=batch, inference_precision=precision)
    for key in ('tile_bias_strength', 'tile_bias_limit_m', 'inference_global_depth',
                'global_max_side', 'global_grid_hw', 'global_blend'):
        if options.get(key) is not None:
            cfg[key] = options[key]
    try:
        net, c, _ = inference_model(cfg, report)
    except KeyError as exc:
        raise ValueError(f'{checkpoint}: missing {exc}. Expected a complete My_code_12 training '
                         'checkpoint with config, rule and model.') from exc
    if not tiled(c):
        raise ValueError('Window translation requires a checkpoint trained with spatial_mode=tiles')
    net.eval().requires_grad_(False)
    bounds = options.get('probe_depth_range_m')
    if bounds is not None and (bounds[0] < c['depth_min']-1e-6 or bounds[1] > c['depth_max']+1e-6):
        raise ValueError(f'Probe range {bounds} exceeds checkpoint range [{c["depth_min"]}, {c["depth_max"]}]')

    @torch.inference_mode()
    def predict(frame, origin_yx, sensor_hw, shift_yx=(0, 0)):
        y = np.asarray(frame)
        if y.ndim != 2 or not y.size or y.dtype != np.float32 or not np.isfinite(y).all():
            raise ValueError('Expected finite linear float32 [H,W] measurement')
        if not y.flags.writeable or not y.flags.c_contiguous:
            y = y.copy(order='C')
        origin = _pair(origin_yx, 'sensor_origin_yx', 0)
        sensor = _pair(sensor_hw, 'sensor_hw', 1)
        if any(a+n > s for a, n, s in zip(origin, y.shape, sensor)):
            raise ValueError(f'Origin {origin} and frame_hw={y.shape} exceed sensor_hw={sensor}')
        if c.get('sensor_hw') is not None and tuple(c['sensor_hw']) != sensor:
            raise ValueError(f"Probe sensor_hw={sensor} differs from checkpoint sensor_hw={c['sensor_hw']}")
        plan = shifted_plan(y.shape, c, shift_yx)
        with torch.autocast(device_type=device.type, enabled=precision != 'float32',
                            dtype=getattr(torch, precision)):
            out, diagnostics = _render(net, torch.from_numpy(y).to(device), c, origin, sensor, plan)
        return out.cpu().numpy(), plan, diagnostics

    return predict, c
