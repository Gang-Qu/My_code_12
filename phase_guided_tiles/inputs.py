"""One native detector ROI shared by all experiments. No checkpoint conversion."""
from pathlib import Path
import sys
import warnings

import numpy as np
import torch

_PARENT = Path(__file__).resolve().parents[1]
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from optical_stage2.frames import _read_signal, _target, list_frames
from data import apply_sensor_crop, center_region
from reconstruct_real import load_checkpoint, sampling_rule
from settings import tiled, validate_spatial


def _check_input_config(c):
    if c.get('expected_hw') is not None or c.get('resize_before_inference_crop', False):
        raise ValueError('Use expected_hw=None and resize_before_inference_crop=False. '
                         'Both models must see the same native pixels; use center_crop_hw for a shared ROI.')
    crop = c.get('center_crop_hw')
    if crop is not None and (not isinstance(crop, (tuple, list)) or len(crop) != 2
                             or any(type(v) is not int or v < 1 for v in crop)):
        raise ValueError(f'center_crop_hw={crop!r} must be None or [height,width] in native pixels')


def _load(c, device, out, mode):
    key = mode + '_checkpoint'
    if not c.get(key) or not Path(c[key]).expanduser().is_file():
        raise FileNotFoundError(f'{key}={c.get(key)!r}: set an existing My_code_12 {mode} .pt file')
    path = Path(c[key]).expanduser()
    try:
        net, saved = load_checkpoint(path, device, strict=True,
                                     report_path=Path(out)/(mode+'_weight_load.json'))
    except (KeyError, TypeError, RuntimeError, ValueError) as e:
        raise ValueError(f'{key}={path}: expected a complete My_code_12 {mode} checkpoint '
                         f'with rule, config and model. Strict load failed: {e}') from e
    if tiled(saved) != (mode == 'tiles'):
        raise ValueError(f'{key}={path}: expected spatial_mode={mode!r}, got {sampling_rule(saved)!r}')
    # Keep architectural settings (including mask seed, learned swaps and refiner)
    # from the weights. Only the incoming measurement defines the common field.
    for name in ('expected_hw', 'center_crop_hw', 'sensor_hw'):
        val = saved.get(name)
        chosen = c.get(name)
        if val is not None and tuple(val) != tuple(chosen or ()):
            warnings.warn(f'{key} was trained with {name}={val}; current {name}={chosen}. '
                          'Check native sensor coordinates and ROI. No resizing is performed.', stacklevel=2)
    saved.update(device=str(device), expected_hw=None, center_crop_hw=c.get('center_crop_hw'),
                 resize_before_inference_crop=False, sensor_hw=c.get('sensor_hw'),
                 inference_precision=c.get('inference_precision', 'float32'),
                 inference_batch_size=c.get('inference_batch_size', 1), use_global_depth=False)
    if mode == 'tiles':
        # Early Tiles checkpoints predate the global training loss. B only
        # needs its shared-weight inference path, never a training objective.
        saved.setdefault('global_loss_weight', 0.)
        saved.setdefault('spatial_mode', 'tiles')
        for name in ('tile_hw', 'overlap_hw', 'global_max_side', 'global_grid_hw',
                     'global_blend', 'tile_bias_strength', 'tile_bias_limit_m'):
            if c.get(name) is not None:
                saved[name] = c[name]
        # B invokes the global overview separately from the original local pass.
        validate_spatial(dict(saved, use_global_depth=True))
        info = f"windows={saved['tile_hw']}, overlap={saved['overlap_hw']}"
    else:
        if c.get('phase_batch_size') is not None:
            saved['inference_batch_size'] = c['phase_batch_size']
        info = (f"grid_xy={saved.get('phase_grid_xy', [4, 2])}, "
                f"mask={saved.get('phase_mask_mode')}, seed={saved.get('phase_mask_seed')}, "
                f"arch={saved.get('phase_arch', 'legacy')}, refiner={saved.get('use_refiner', False)}")
    if type(saved['inference_batch_size']) is not int or saved['inference_batch_size'] < 1:
        raise ValueError(f'{mode}: inference_batch_size/phase_batch_size must be a positive integer')
    validate_spatial(saved)
    print(f'[{mode}] {sampling_rule(saved)}, {info}', flush=True)
    return net.requires_grad_(False).eval(), saved


def load_models(c, device, out):
    """Strictly restore two independent My_code_12 runs; return both models and configs."""
    _check_input_config(c)
    device = torch.device(device)
    precision = c.get('inference_precision', 'float32')
    if precision not in ('float32', 'float16', 'bfloat16'):
        raise ValueError(f'inference_precision={precision!r}: use float32, float16 or bfloat16')
    if precision != 'float32' and device.type != 'cuda':
        raise ValueError('float16/bfloat16 inference requires CUDA. Select inference_precision="float32".')
    if precision == 'bfloat16':
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError('bfloat16 requires compatible CUDA hardware')
    t, tc = _load(c, device, out, 'tiles')
    p, pc = _load(c, device, out, 'phase')
    return t, tc, p, pc


def list_inputs(c, split):
    _check_input_config(c)
    if split not in ('sim', 'real'):
        raise ValueError(f"split={split!r} must be 'sim' or 'real'")
    # No training split is consumed. An existing set of training frames can also
    # be used as a labelled diagnostic, provided it is not called a holdout.
    return list_frames(dict(c, train_y=None, train_depth=None), 'val' if split == 'sim' else 'real')


def read_input(c, split, pair):
    """Read and calibrate only once. GT exclusion never changes a model input."""
    _check_input_config(c)
    image, depth = pair
    real = split == 'real'
    if split not in ('real', 'sim') or real != (depth is None):
        raise ValueError(f'Invalid split={split!r}, depth path={depth!r}; simulation requires paired labels')
    y, valid_measurement, sensor = _read_signal(image, c, real)
    region, meta = center_region(y.shape, y.shape, c)
    apply_sensor_crop(meta, sensor)
    measured = np.ascontiguousarray(valid_measurement[region])
    if not measured.any():
        raise ValueError(f'{image}: no usable measurement in the selected ROI')
    # Check any GT coordinate tags against the detector inferred from the image,
    # including when the caller did not explicitly specify sensor_hw.
    registered = dict(c, sensor_hw=sensor['sensor_hw'])
    gt, valid = (None, None) if real else _target(depth, registered, y.shape, sensor, region, measured)
    return dict(name=Path(image).stem, y=np.ascontiguousarray(y[region]), gt=gt, valid=valid,
                measurement_valid=measured, origin_yx=tuple(meta['sensor_origin_yx']),
                sensor_hw=tuple(meta['sensor_hw']))


@torch.no_grad()
def phase_inference(net, cfg, frame, device):
    """Reconstruct one full ROI in checkpoint sampling order. Do not use GT or resize."""
    image = torch.from_numpy(frame['y']).to(device=device, dtype=torch.float32)
    options = {}
    if cfg.get('phase_arch') == 'fusion':
        options.update(sensor_origin_yx=frame['origin_yx'], sensor_hw=frame['sensor_hw'])
    precision = cfg['inference_precision']
    with torch.autocast(image.device.type, dtype=getattr(torch, precision), enabled=precision!='float32'):
        z = net.forward_frame(image, cfg['inference_batch_size'], **options).float()
    if z.shape != image.shape or not torch.isfinite(z).all():
        raise FloatingPointError(f"{frame['name']}: invalid Phase depth, expected finite {tuple(image.shape)}, "
                                 f"got {tuple(z.shape)}")
    return z
