"""Native-pixel inputs for optical fusion. Profiles apply before any sensor crop."""
from pathlib import Path
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if 'data' in sys.modules and Path(getattr(sys.modules['data'], '__file__', '') or '').resolve() != _ROOT/'data.py':
    raise ImportError('Another data.py is loaded. Run My_code_12 optical_stage2 in a fresh process.')
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from camera_input import sensor_geometry
from data import (apply_sensor_crop, center_region, convert_measurement,
                  real_image_files, measurement, paired_files, read_array)


def list_frames(cfg, split):
    """Enumerate matched raw paths. Never resample, prepare or filter by depth coverage."""
    if split not in ('train', 'val', 'real'):
        raise ValueError(f"Unknown split={split!r}, expected train / val / real")

    def folder(key):
        path = cfg.get(key)
        if not path or not Path(path).expanduser().is_dir():
            raise FileNotFoundError(f"{key}={path!r}: set an existing directory")
        return Path(path).expanduser().resolve()

    if split == 'real':
        images = real_image_files(dict(cfg, real_dir=folder('real_dir')))
        frames = [(image, None) for image in images]
    else:
        y, z = folder(f'{split}_y'), folder(f'{split}_depth')
        if y == z:
            raise ValueError(f"{split}_y and {split}_depth must use different folders: {y}")
        other = 'train' if split == 'val' else 'val'
        for key in (f'{other}_y', f'{other}_depth'):
            if cfg.get(key) and Path(cfg[key]).expanduser().resolve() in (y, z):
                raise ValueError(f"Train/val overlap: {key}={cfg[key]} is also in the {split} split")
        frames = paired_files(y, z, training=(split == 'train'), config=cfg)
    names = set()
    for image, depth in frames:
        if image.stem in names:
            raise ValueError(f"Ambiguous {split} output name {image.stem!r} in {image.parent}")
        names.add(image.stem)
        if depth is not None and image.resolve() == depth.resolve():
            raise ValueError(f"Measurement and depth point to the same file: {image}")
    return frames


def _read_signal(path, c, real):
    meta = {}
    profile = 'real_camera_profile' if real else 'sim_camera_profile'
    if c.get(profile) or (real and (c.get('real_flat_correction', False) is not False
                                    or c.get('real_black_dn') is not None or c.get('real_dn_per_unit') is not None)):
        y, valid = measurement(path, c, real=real, sensor_meta=meta)
    else:
        tags = {}
        a = read_array(path, check_camera_units=True, sensor_tags=tags)
        units = tags.get('units')
        if units not in (None, 'linear'):
            raise ValueError(f"{path}: units={units!r}; select the linear measurement or calibrated DN TIFF")
        if units == 'linear' and c['input_encoding'] != 'linear':
            raise ValueError(f"{path}: tagged linear TIFF conflicts with input_encoding={c['input_encoding']}")
        if a.dtype == np.uint16 and units is None and not c.get('allow_legacy_uint16', False):
            option = ' or set real_black_dn and real_dn_per_unit' if real else ' and a tagged DN TIFF'
            raise ValueError(f"{path}: untagged uint16; for camera DN use {profile}{option}. "
                             "Set allow_legacy_uint16=True only for intentional legacy scaling.")
        optical = tags.get('optical_config_v1')
        digest = optical.get('checkpoint_sha256') if isinstance(optical, dict) else None
        expected = c.get('stage2_field_sha256')
        if not real and digest and expected and digest != expected:
            raise ValueError(f"{path}: optical_config_v1.checkpoint_sha256 differs from the Global Basis "
                             "checkpoint; select the matching simulated measurements")
        y, valid = convert_measurement(a, c, path)
        meta.update(sensor_geometry(path, y.shape, c, tags, real=real))
    return y, valid, meta


def _target(path, c, source_hw, sensor_meta, region, measured):
    tags = {}
    z = read_array(path, sensor_tags=tags)
    if z.shape != source_hw:
        raise ValueError(f"{path}: registered depth shape {z.shape} differs from measurement {source_hw}. "
                         "Use the corresponding depth_gt TIFF without resizing.")
    scale = float(c['depth_scale'])
    units = tags.get('units')
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"depth_scale={scale!r} must be finite and positive, in metres per unit")
    factors = {'m': 1., 'mm': .001, 'cm': .01}
    if units is not None and (units not in factors or not np.isclose(scale, factors[units], atol=0, rtol=1e-6)):
        raise ValueError(f"{path}: depth units={units!r} conflict with depth_scale={scale}. "
                         "Use metric ground truth and the corresponding scale.")
    if tags.get('sensor_hw') is not None or tags.get('origin_xy') is not None:
        # Untagged origins on registered depth refer to the same sensor ROI as the measurement.
        y, x = sensor_meta['sensor_origin_yx']
        sensor_geometry(path, source_hw, dict(c, sim_origin_xy=(x+1, y+1)), tags, real=False)
    z = z[region].astype(np.float32, copy=False)
    if scale != 1.:
        z = z * np.float32(scale)
    lo, hi = c['depth_min'], c['depth_max']
    if not 0 < lo < hi < np.inf:
        raise ValueError(f"Invalid metric range depth_min={lo}, depth_max={hi}")
    valid = measured & np.isfinite(z) & (z >= lo) & (z <= hi)
    if not valid.all() or not z.flags.writeable:
        z = np.where(valid, z, np.float32(0))
    return np.ascontiguousarray(z), valid


def read_frame(cfg, split, pair, sensor_hw):
    """Return [H,W] linear intensity, masks, metric GT and zero-based absolute YX origin."""
    image, depth = pair
    real = split == 'real'
    if split not in ('real', 'train', 'val') or real != (depth is None):
        raise ValueError(f"Invalid split={split!r} or depth path={depth!r}. Set a depth path for train/val, None for real.")
    if cfg.get('expected_hw') is not None:
        raise ValueError("Set expected_hw=None. Resizing the encoded measurement changes PSF sampling.")
    if cfg.get('sensor_hw') is not None and tuple(cfg['sensor_hw']) != tuple(sensor_hw):
        raise ValueError(f"sensor_hw={cfg['sensor_hw']} differs from Global Basis sensor_hw={sensor_hw}")
    c = dict(cfg, sensor_hw=tuple(sensor_hw))
    y, measured, sensor = _read_signal(image, c, real)
    region, meta = center_region(y.shape, y.shape, c)
    apply_sensor_crop(meta, sensor)
    measured = np.ascontiguousarray(measured[region])
    z, valid = (None, None) if real else _target(depth, c, y.shape, sensor, region, measured)
    return dict(name=Path(image).stem, y=np.ascontiguousarray(y[region]), gt=z, valid=valid,
                measurement_valid=measured, origin_yx=tuple(meta['sensor_origin_yx']),
                sensor_hw=tuple(meta['sensor_hw']))
