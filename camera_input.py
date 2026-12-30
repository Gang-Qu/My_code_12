"""Decode raw sensor DN before any crop, resize, phase sampling or DA normalization."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from PIL import Image
import tifffile


@lru_cache(maxsize=2)
def _profile(path, mtime_ns, size):
    raw = path.read_bytes()
    p = json.loads(raw.decode('utf-8-sig'))
    if p.get('schema') not in (None, 'dh_detector_v1'):
        raise ValueError(f'{path}: unsupported detector profile schema')
    for key in ('scene_camera_black_dn', 'scene_camera_dn_per_unit', 'scene_camera_white_dn'):
        if key not in p:
            raise ValueError(f'{path}: missing {key}')
    if p.get('gain_source') == 'provisional':
        warnings.warn(f'{path}: DN scale is provisional. Check against an independent scene.', stacklevel=2)
    hw = tuple(p.get('sensor_hw', ()))
    if 'schema' in p and (len(hw) != 2 or any(type(n) is not int or n <= 0 for n in hw)):
        raise ValueError(f'{path}: invalid sensor_hw')
    field = None
    if p.get('use_empirical_flat'):
        grid = np.asarray(p['response_grid'], np.float32)
        if not hw or grid.ndim != 2 or not grid.size or not np.isfinite(grid).all() or grid.min() <= 0:
            raise ValueError(f'{path}: invalid response_grid')
        field = np.asarray(Image.fromarray(grid).resize(hw[::-1], Image.Resampling.BILINEAR))
    hot = np.asarray(p.get('hot_yx', []), np.int64).reshape(-1, 2)
    if hot.size and (not hw or (hot < 0).any() or (hot >= hw).any()):
        raise ValueError(f'{path}: hot_yx outside sensor')
    return p, hw, field, hot, hashlib.sha256(raw).hexdigest()


def profile_for(path):
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return _profile(path, stat.st_mtime_ns, stat.st_size)


def _repair(y, valid, repair):
    """Local median of valid neighbors for sparse hot/nonfinite pixels only."""
    rows, cols = np.nonzero(repair)
    dy, dx = np.mgrid[-1:2, -1:2].reshape(2, 9)
    for start in range(0, len(rows), 32768):
        sy, sx = rows[start:start+32768], cols[start:start+32768]
        yy, xx = sy[:, None] + dy, sx[:, None] + dx
        inside = (yy >= 0) & (xx >= 0) & (yy < y.shape[0]) & (xx < y.shape[1])
        yy[~inside] = xx[~inside] = 0
        use = inside & valid[yy, xx]
        keep = use.any(1)
        if keep.any():
            samples = np.where(use, y[yy, xx], np.nan)
            y[sy[keep], sx[keep]] = np.nanmedian(samples[keep], axis=1)


def sensor_geometry(path, shape, c, tags, *, real, profile_hw=()):
    """Resolve a native file's 1-based (x,y) into an absolute sensor (row,col)."""
    def agree(*sources):
        first = None
        for name, value in sources:
            if value is None:
                continue
            if (not isinstance(value, (list, tuple)) or len(value) != 2 or
                    any(type(n) is not int or n < 1 for n in value)):
                raise ValueError(f'{path}: {name}={value!r} must contain two positive integers')
            if first is not None and tuple(value) != first[1]:
                raise ValueError(f'{path}: {name}={value} conflicts with {first[0]}={first[1]}')
            first = name, tuple(value)
        return first[1] if first else None

    key = 'real_origin_xy' if real else 'sim_origin_xy'
    hw = agree(('TIFF sensor_hw', tags.get('sensor_hw')), ('camera sensor_hw', profile_hw or None),
               ('sensor_hw', c.get('sensor_hw')))
    xy = agree(('TIFF origin_xy', tags.get('origin_xy')), (key, c.get(key)))
    if hw is None:
        if xy is not None and xy != (1, 1):
            raise ValueError(f'{path}: origin_xy={xy} describes a crop. Set sensor_hw=[height,width].')
        hw = tuple(shape)
    if xy is None:
        if tuple(shape) != hw:
            raise ValueError(f'{path}: file shape {shape} differs from sensor_hw={hw}. '
                             f'Specify {key}=[x,y] starting at 1 for a native crop.')
        xy = (1, 1)
    start = [xy[1]-1, xy[0]-1]
    if any(i+n > limit for i, n, limit in zip(start, shape, hw)):
        raise ValueError(f'{path}: origin_xy={xy} and file shape {shape} exceed sensor_hw={hw}')
    return dict(sensor_hw=list(hw), sensor_origin_yx=start)


def _raw_uint16(path, key):
    if path.suffix.lower() not in ('.tif', '.tiff'):
        raise ValueError(f'{key}={path}: dark/flat correction requires an original uint16 TIFF')
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        tags = (tif.shaped_metadata or [{}])[0] or {}
        if (len(tif.pages) != 1 or len(page.shape) != 2 or page.photometric.name != 'MINISBLACK'
                or page.dtype != np.uint16 or tags.get('units') not in (None, 'DN')
                or tags.get('profile_sha256')):
            raise ValueError(f'{key}={path}: expected one uncalibrated uint16 grayscale sensor frame')
        return page.asarray(), tags


def _reference(c, key):
    if not c.get(key):
        raise ValueError(f'real_flat_correction=True requires {key} (full sensor uint16 TIFF)')
    path = Path(c[key]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'{key}={path}: reference TIFF does not exist')
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=1)
def _flat_references(dark_id, flat_id, white, minimum, hot):
    # Cache only the latest full-sensor pair. File changes invalidate the cache.
    if dark_id[0] == flat_id[0]:
        raise ValueError('real_dark_tiff and real_flat_tiff must be different files')
    dark, dt = _raw_uint16(dark_id[0], 'real_dark_tiff')
    flat, ft = _raw_uint16(flat_id[0], 'real_flat_tiff')
    if dark.shape != flat.shape:
        raise ValueError(f'real_dark_tiff shape {dark.shape} differs from real_flat_tiff {flat.shape}')
    for key, tags in (('real_dark_tiff', dt), ('real_flat_tiff', ft)):
        if tuple(tags.get('sensor_hw', dark.shape)) != dark.shape or tuple(tags.get('origin_xy', (1,1))) != (1,1):
            raise ValueError(f'{key} must cover the full sensor at origin_xy=[1,1]')
    denominator = np.subtract(flat, dark, dtype=np.float32)
    invalid = (dark >= white) | (flat >= white) | (denominator < minimum)
    if hot is not None:
        invalid |= dark >= hot
    if invalid.all():
        raise ValueError('No usable real_flat_tiff pixels. Check dark/flat order, real_flat_min_dn, '
                         'real_dark_hot_dn and real_white_dn.')
    denominator[invalid] = 0.
    print(f'[real flat] (scene - dark) / (flat - dark), hw={dark.shape}, '
          f'invalid reference={invalid.mean():.3%}, min={minimum:g} DN, '
          f'dark={dark_id[0]}, flat={flat_id[0]}', flush=True)
    return dark, denominator


def flat_references(c):
    """Load full-sensor references once for reconstruction and input diagnostics."""
    if c.get('real_flat_correction') is not True:
        raise ValueError('real_flat_correction must be True or False')
    if c.get('real_camera_profile') or any(c.get(k) is not None for k in ('real_black_dn','real_dn_per_unit')):
        warnings.warn('real_flat_correction=True overrides real_camera_profile, real_black_dn and '
                      'real_dn_per_unit. No extra scaling is applied.', stacklevel=2)
    white = c.get('real_white_dn', 65504.)
    minimum = c.get('real_flat_min_dn', 16.)
    hot = c.get('real_dark_hot_dn', 1000.) if c.get('repair_hot_pixels', True) else None
    for key, value in (('real_white_dn', white), ('real_flat_min_dn', minimum), ('real_dark_hot_dn', hot)):
        if key == 'real_dark_hot_dn' and value is None:
            continue
        if type(value) not in (int, float) or not 0 < value <= 65535:
            raise ValueError(f'{key}={value!r}: expected a positive DN threshold up to 65535')
    return _flat_references(_reference(c, 'real_dark_tiff'), _reference(c, 'real_flat_tiff'),
                            white, minimum, hot)


def decode_dark_flat(path, c, sensor_meta=None):
    """Direct per-pixel white-reference ratio in the original sensor coordinates."""
    dark, denom = flat_references(c)
    raw, tags = _raw_uint16(Path(path), 'real measurement')
    sensor = sensor_geometry(path, raw.shape, c, tags, real=True, profile_hw=dark.shape)
    if sensor_meta is not None:
        sensor_meta.update(sensor)
    r, x = sensor['sensor_origin_yx']
    roi = np.s_[r:r+raw.shape[0], x:x+raw.shape[1]]
    ref = denom[roi]
    valid = (ref > 0) & (raw < c.get('real_white_dn', 65504.))
    if not valid.any():
        raise ValueError(f'{path}: no usable pixels after dark/flat correction in this sensor region')
    y = np.subtract(raw, dark[roi], dtype=np.float32)
    np.divide(y, ref, out=y, where=valid)
    if not valid.all():
        repair = ~valid
        y[repair] = 0.
        _repair(y, valid, repair)
    return y, valid


def decode_dn(path, c, *, real, sensor_meta=None):
    """Return linear sensor intensity and a mask for original usable samples."""
    profile = c.get('real_camera_profile' if real else 'sim_camera_profile')
    if profile:
        p, hw, field, hot, fingerprint = profile_for(profile)
        black, gain, white = (float(p[k]) for k in (
            'scene_camera_black_dn', 'scene_camera_dn_per_unit', 'scene_camera_white_dn'))
    else:
        if not real or c.get('real_black_dn') is None or c.get('real_dn_per_unit') is None:
            raise ValueError('Provide real_camera_profile or both real_black_dn and real_dn_per_unit')
        black, gain, white = float(c['real_black_dn']), float(c['real_dn_per_unit']), float(c['real_white_dn'])
        hw, field, hot, fingerprint = (), None, np.empty((0,2), np.int64), None
    if not np.isfinite([black, gain, white]).all() or gain <= 0 or not 0 <= black < white <= 65535:
        raise ValueError(f'{path}: invalid camera black={black}, DN per unit={gain}, white={white}')
    if Path(path).suffix.lower() not in ('.tif','.tiff'):
        raise ValueError(f'{path}: calibrated input expects a single-channel linear DN TIFF')
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if len(tif.pages) != 1 or len(page.shape) != 2 or page.photometric.name != 'MINISBLACK':
            raise ValueError(f'{path}: expected one MINISBLACK raw sensor plane')
        meta = (tif.shaped_metadata or [{}])[0] or {}
        if meta.get('units') in ('linear', 'preview', 'm'):
            raise ValueError(f'{path}: use the optical TIFF directly without a camera profile, or select camera_uint16')
        if not real and meta.get('units') != 'DN':
            raise ValueError(f'{path}: sim_camera_profile requires a tagged camera_uint16 TIFF')
        if meta.get('profile_sha256') and meta['profile_sha256'] != fingerprint:
            raise ValueError(f'{path}: camera profile differs from that used to generate the image')
        if meta.get('units') == 'DN' and (
                any(key in meta and not np.isclose(meta[key], value) for key, value in
                    [('black_dn', black), ('white_dn', white), ('dn_per_linear_unit', gain)])
                or bool(meta.get('empirical_flat')) != (field is not None)):
            raise ValueError(f'{path}: camera scaling or empirical flat differs from simulation')
        if page.dtype.kind not in 'uf':
            raise ValueError(f'{path}: expected unsigned or floating sensor DN')
        y = page.asarray().astype(np.float32, copy=False)
    h, w = y.shape
    if sensor_meta is not None:
        sensor_meta.update(sensor_geometry(path, y.shape, c, meta, real=real, profile_hw=hw))
        r, x = sensor_meta['sensor_origin_yx']
    else:
        # Legacy phase mode does not require a full sensor size for a scalar calibration.
        origin = c.get('real_origin_xy') if real else None
        if origin is not None and 'origin_xy' in meta and tuple(origin) != tuple(meta['origin_xy']):
            raise ValueError(f'{path}: real_origin_xy conflicts with the recorded origin_xy')
        if origin is None:
            origin = meta.get('origin_xy')
        if hw and y.shape != hw and origin is None:
            raise ValueError(f'{path}: shape {y.shape} differs from sensor_hw={hw}. '
                             'For an unscaled sensor crop, specify real_origin_xy=(x,y) starting at 1.')
        if origin is None:
            origin = (1, 1)
        if len(origin) != 2 or any(type(n) is not int or n < 1 for n in origin):
            raise ValueError(f'{path}: expected 1-based integer origin_xy, got {origin}')
        x, r = origin[0]-1, origin[1]-1
        if hw and (r+h > hw[0] or x+w > hw[1] or tuple(meta.get('sensor_hw', hw)) != hw):
            raise ValueError(f'{path}: sensor ROI {origin}, {y.shape} incompatible with {hw}')
    repair = ~np.isfinite(y)
    if repair.all():
        raise ValueError(f'{path}: no finite detector measurements')
    if (not real or meta.get('units') != 'DN') and np.nanmax(y) <= 1 and black > 1:
        raise ValueError(f'{path}: appears normalized, expected unscaled sensor DN')
    valid = ~repair & (y < white)
    y[repair] = black
    if c.get('repair_hot_pixels', True) and (real or meta.get('hot_replay', True)):
        rows, cols = (hot - (r, x)).T
        k = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        repair[rows[k], cols[k]] = True
        valid[repair] = False
    if not valid.any():
        raise ValueError(f'{path}: no usable sensor pixels below white_dn={white}')
    # Preserve background fluctuations and values above one in linear units.
    y -= black
    y /= gain
    if field is not None:
        y /= field[r:r+h, x:x+w]
    if repair.any():
        y[repair] = 0.
        _repair(y, valid, repair)
    if not np.isfinite(y).all():
        raise ValueError(f'{path}: non-finite calibrated signal, check the profile scale')
    return y, valid
