"""Frozen My_code_12 inference for native, already calibrated float32 optical frames."""
from pathlib import Path
import sys

import numpy as np
import torch

# My_code_12 scripts import sibling modules by name. Run the optical simulator
# in a separate process, since My_code_11 has its own unrelated data.py.
_ROOT = Path(__file__).resolve().parents[1]
if 'data' in sys.modules and Path(getattr(sys.modules['data'], '__file__', '') or '').resolve() != _ROOT/'data.py':
    raise ImportError('Another data.py is loaded. Run the My_code_12 probe in a fresh Python process.')
sys.path.insert(0, str(_ROOT))
import sampling
from phase_fusion import check_origin
from reconstruct_real import inference_model, inference_options, reconstruct
from settings import SETTINGS, tiled


def load_predictor(checkpoint, device, options, report_path):
    """Return predict(linear_frame_hw, origin_yx_zero_based, sensor_hw) -> metric depth arrays.

    Geometry and radiometry are handled upstream. Keep the training checkpoint's
    architecture and sampling rule, including learned switches and tile correction.
    """
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(f'Missing My_code_12 training checkpoint: {checkpoint!r}')
    report = Path(report_path)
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
               inference_geometry='checkpoint', strict_inference_weights=True,
               inference_batch_size=batch, inference_precision=precision)
    try:
        net, c, _ = inference_model(cfg, report)
    except KeyError as exc:
        raise ValueError(f'{checkpoint}: missing {exc}. Expected My_code_12 epoch_*.pt '
                         'with config, rule and model, not standalone DA or Global Basis weights.') from exc
    net.eval().requires_grad_(False)
    bounds = options.get('probe_depth_range_m')
    if bounds is not None:
        lo, hi = c['depth_min'], c['depth_max']
        if bounds[0] < lo-1e-6 or bounds[1] > hi+1e-6:
            raise ValueError(f'Probe depth_range_m={bounds} exceeds checkpoint range [{lo}, {hi}]. '
                             'Use a checkpoint covering the experiment. A clipped output cannot follow the code.')
    device = next(net.parameters()).device  # Resolve 'cuda' to its actual index for mask reuse.
    fusion = c.get('phase_arch') == 'fusion'
    phase = not tiled(c)
    if phase:
        print(f"[probe] mask={net.mask_mode}, seed={net.mask_seed}, grid_xy={net.grid_xy}, "
              f"coordinates={'sensor' if fusion else 'ROI-relative'}", flush=True)
    if c.get('input_encoding', 'linear') != 'linear' or c.get('black_level', 0.) != 0. or (
            c.get('white_level') not in (None, 1.) or c.get('gain', 1.) != 1.):
        print('[probe] Non-default training radiometry. Supply already converted linear '
              'measurements. The probe applies no gain, black level, sRGB or min-max scaling.', flush=True)

    checked = set()

    @torch.inference_mode()
    def predict(measurement, origin_yx, sensor_hw):
        y = np.asarray(measurement)
        if y.ndim != 2 or not y.size or y.dtype != np.float32 or not np.isfinite(y).all():
            raise ValueError('Expected finite linear float32 [H,W] measurement')
        if not y.flags.writeable or not y.flags.c_contiguous:
            y = y.copy(order='C')
        origin_yx, sensor_hw = (tuple(int(v) if isinstance(v, np.integer) else v for v in pair)
                                for pair in (origin_yx, sensor_hw))
        check_origin(y.shape, origin_yx, sensor_hw)
        if c.get('sensor_hw') is not None and tuple(c['sensor_hw']) != sensor_hw:
            raise ValueError(f"Probe sensor_hw={sensor_hw} differs from checkpoint sensor_hw={c['sensor_hw']}")
        expected = c.get('center_crop_hw') or c.get('expected_hw')
        if phase and expected and tuple(expected) != y.shape and y.shape not in checked:
            print(f"[warning] checkpoint phase input {expected}, probe frame {y.shape}. "
                  "Using the probe's native input without another resize/crop. "
                  "Match geometry in run_generate.py before interpreting accuracy.", flush=True)
            checked.add(y.shape)
        meta = dict(sensor_origin_yx=tuple(origin_yx), sensor_hw=tuple(sensor_hw))
        if phase:
            # Populate only the probe's own deterministic mask cache. The legacy
            # 4x2 rule also reads a cache even when mask_mode is learned.
            original = sampling.MASK_DIR
            try:
                sampling.MASK_DIR = report.parent/'probe_masks'
                net._base_coords(y.shape, device)
            finally:
                sampling.MASK_DIR = original
        if fusion:
            with torch.autocast(device_type=device.type, enabled=precision != 'float32',
                                dtype=getattr(torch, precision)):
                final, coarse = net.forward_frame(torch.from_numpy(y).to(device), batch,
                                                  return_aux=True, **meta)
            outputs = dict(final=final.float().cpu().numpy(), coarse=coarse.float().cpu().numpy())
        else:
            outputs = dict(final=reconstruct(net, y, c, device, meta=meta))
        for key, depth in outputs.items():
            if depth.shape != y.shape or not np.isfinite(depth).all():
                raise FloatingPointError(f'{key}: expected finite HxW depth for {y.shape}, got {depth.shape}')
        return outputs

    return predict
