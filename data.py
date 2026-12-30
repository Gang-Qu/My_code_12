"""Exact interleaved/tiled packing, common radiometry and paired datasets."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import tifffile
from settings import SETTINGS, tiled

TIFF_EXT = {'.tif', '.tiff'}
EXT = TIFF_EXT | {'.png', '.jpg', '.jpeg', '.bmp'}
_DEFAULT_EXTENSIONS = {
    'train_image_extensions': sorted(TIFF_EXT),
    'depth_extensions': sorted(TIFF_EXT),
    'val_image_extensions': sorted(EXT),
    'real_image_extensions': sorted(EXT),
}


def read_array(path, *, check_camera_units=False, sensor_tags=None):
    path=Path(path)
    if path.suffix.lower() in ('.tif','.tiff'):
        with tifffile.TiffFile(path) as f:
            if len(f.pages)!=1:raise ValueError(f'Expected one image, not multipage TIFF: {path}')
            meta = ((f.shaped_metadata or [{}])[0] or {}) if check_camera_units or sensor_tags is not None else {}
            if check_camera_units and meta.get('units') == 'DN':
                raise ValueError(f'{path}: tagged detector DN data. Set sim_camera_profile for a simulated '
                                 'camera_uint16 folder or real_camera_profile for real inference.')
            if sensor_tags is not None:
                sensor_tags.update(meta)
            return f.pages[0].asarray()
    with Image.open(path) as im:
        if im.mode == "P":
            im = im.convert("RGB")
        return np.asarray(im)

def check_clip_depth_range(path, tags, c):
    """A clipped target must correspond to the PSF sampled by the simulator."""
    optical = tags.get('optical_config_v1')
    if not isinstance(optical, dict) or optical.get('depth_range_m') is None:
        return  # Legacy linear TIFFs have no simulation fingerprint.
    saved = optical['depth_range_m']
    requested = [c['depth_min'], c['depth_max']]
    if (not isinstance(saved, (list, tuple)) or len(saved) != 2
            or not all(type(v) in (int, float) for v in saved)
            or not np.allclose(saved, requested, rtol=1e-6, atol=1e-7)):
        raise ValueError(f"{path}: train_depth_policy='clip' requires optical_config_v1.depth_range_m="
                         f"{saved!r} to match [depth_min, depth_max]={requested!r}. "
                         "Match the simulated PSF range or use train_depth_policy='ignore'.")


def measurement(path, c, *, real=False, sensor_meta=None, check_depth_range=False):
    if real and c.get('real_flat_correction', False) is not False:
        from camera_input import decode_dark_flat
        return decode_dark_flat(path, c, sensor_meta)
    profile = c.get('real_camera_profile' if real else 'sim_camera_profile')
    manual = real and (c.get('real_black_dn') is not None or c.get('real_dn_per_unit') is not None)
    if manual and profile:
        raise ValueError('Set real_camera_profile or manual real_black_dn and real_dn_per_unit, not both')
    if profile or manual:
        from camera_input import decode_dn
        if c['input_encoding'] != 'linear' or c['black_level'] != 0 or c['white_level'] is not None or c['gain'] != 1:
            raise ValueError('Calibrated DN requires linear inputs, black_level=0, white_level=None and gain=1')
        return decode_dn(path, c, real=real, sensor_meta=sensor_meta)
    tags = {} if sensor_meta is not None or check_depth_range else None
    a = read_array(path, check_camera_units=True, sensor_tags=tags)
    if check_depth_range:
        check_clip_depth_range(path, tags, c)
    if real and (a.dtype == np.uint16 or (a.dtype.kind == 'f' and np.nanmax(a) > 10)):
        import warnings
        warnings.warn(f'{path}: no real_camera_profile, using legacy intensity scaling. '
                      'Set the camera profile for raw DN.', stacklevel=2)
    y, valid = convert_measurement(a, c, path)
    if sensor_meta is not None:
        from camera_input import sensor_geometry
        sensor_meta.update(sensor_geometry(path, y.shape, c, tags, real=real))
    return y, valid

def convert_measurement(a, c, path):
    dtype=a.dtype
    if a.ndim==3 and a.shape[-1] in (3,4):a=a[...,:3]
    elif a.ndim!=2:raise ValueError(f'Expected gray/RGB image: {path}')
    valid=np.isfinite(a).all(-1) if a.ndim==3 else np.isfinite(a)
    # Native optical TIFFs already use the final units. Skip several 77 MiB
    # copies per full-sensor frame, including on the exact first-epoch audit.
    if (a.ndim == 2 and dtype == np.float32 and c['input_encoding'] == 'linear'
            and c['black_level'] == 0. and c['white_level'] is None and c['gain'] == 1.):
        if a.flags.writeable and valid.all():
            return a, valid
        return np.where(valid, a, np.float32(0)), valid
    a=np.nan_to_num(a.astype(np.float32),nan=0.,posinf=0.,neginf=0.)
    white=c['white_level']
    if white is None:white=float(np.iinfo(dtype).max) if np.issubdtype(dtype,np.integer) else 1.
    black=float(c['black_level']);gain=float(c['gain'])
    if not np.isfinite([black,white,gain]).all() or white<=black or gain<=0:raise ValueError('Invalid radiometry')
    a=(a-black)/(white-black)
    if c['input_encoding']=='srgb':a=np.where(a<=.04045,a/12.92,(np.maximum(a+.055,0)/1.055)**2.4)
    elif c['input_encoding']!='linear':raise ValueError('Invalid input_encoding')
    if a.ndim==3:a=(a*np.array([.2126,.7152,.0722],np.float32)).sum(-1)
    a=a*gain
    if not np.isfinite(a).all():raise ValueError('Nonfinite converted measurement')
    return a.astype(np.float32),valid

def model_input(y):
    if y.ndim!=3:raise ValueError('Expected B,H,W')
    rgb=y[:,None].expand(-1,3,-1,-1)
    mean=y.new_tensor([.485,.456,.406])[None,:,None,None]
    std=y.new_tensor([.229,.224,.225])[None,:,None,None]
    return (rgb-mean)/std

def resize_pair(y, measurement_valid, depth, expected_hw):
    """Map registered, full-field measurement and depth onto the preparation grid."""
    if depth.ndim != 2:
        raise ValueError(f'Expected single-channel metric depth image, got {depth.shape}')
    if expected_hw is None:
        if y.shape != depth.shape:
            raise ValueError(f'Measurement and depth shapes differ: {y.shape}, {depth.shape}')
        return y, measurement_valid, depth

    y, measurement_valid = resize_measurement(y, measurement_valid, expected_hw)
    height, width = expected_hw
    size = (width, height)
    if depth.shape != (height, width):
        depth = np.asarray(Image.fromarray(depth).resize(size, Image.Resampling.NEAREST))
    return y, measurement_valid, depth


def resize_measurement(y, valid, expected_hw):
    if expected_hw is None:
        return y, valid
    height, width = expected_hw
    size = (width, height)
    if y.shape != (height, width):
        bilinear = Image.Resampling.BILINEAR
        y = np.array(Image.fromarray(y).resize(size, bilinear))
        # Conservatively exclude any measurement influenced by invalid source pixels.
        invalid = (~valid).astype(np.float32)
        valid = np.asarray(Image.fromarray(invalid).resize(size, bilinear)) == 0
    return y, valid


def center_region(source_hw, resized_hw, c):
    h, w = resized_hw
    target = c.get('center_crop_hw') or resized_hw
    ch, cw = target
    if not (0 < ch <= h and 0 < cw <= w):
        raise ValueError(f'center_crop_hw={target} exceeds resized frame {resized_hw}')
    r, col = (h-ch)//2, (w-cw)//2
    region = np.s_[r:r+ch, col:col+cw]
    return region, dict(source_hw=list(source_hw), resized_hw=list(resized_hw),
                        crop_origin_yx=[r, col], hw=[ch,cw])


def apply_sensor_crop(meta, sensor_meta, *, require_full=False):
    """Keep the file-relative crop and record its absolute sensor position separately."""
    if meta['source_hw'] != meta['resized_hw']:
        raise ValueError('Native sensor coordinates require expected_hw=None. Resizing changes the PSF scale.')
    origin = [a+b for a, b in zip(sensor_meta['sensor_origin_yx'], meta['crop_origin_yx'])]
    hw = sensor_meta['sensor_hw']
    if require_full and (any(origin) or tuple(meta['hw']) != tuple(hw)):
        raise ValueError(f"Using a tiles coordinate prior in phase requires the full sensor. "
                         f"Got sensor_origin_yx={origin}, frame_hw={meta['hw']}, sensor_hw={hw}. "
                         "Load the full image or a phase checkpoint trained on the same ROI.")
    if any(i < 0 or i+n > limit for i, n, limit in zip(origin, meta['hw'], hw)):
        raise ValueError(f"Crop sensor_origin_yx={origin}, hw={meta['hw']} outside sensor_hw={hw}")
    meta.update(sensor_hw=list(hw), sensor_origin_yx=origin)


def configured_extensions(config, key):
    # Older settings.py files and checkpoints predate the four format keys.
    # Do not index SETTINGS in a get() default: Python evaluates it eagerly.
    if key not in _DEFAULT_EXTENSIONS:
        raise ValueError(f'Unknown image extension setting: {key}')
    values = config.get(key, SETTINGS.get(key, _DEFAULT_EXTENSIONS[key]))
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple)) or not values or not all(isinstance(v, str) for v in values):
        raise ValueError(f'{key}: expected an extension or a nonempty list of extensions')
    extensions = {'.' + v.strip().lower().removeprefix('.') for v in values}
    if not extensions <= EXT:
        raise ValueError(f'{key}: unsupported extensions {sorted(extensions - EXT)}; supported: {sorted(EXT)}')
    return extensions


def paired_files(image_dir, depth_dir, *, training=False, config=None):
    c = SETTINGS if config is None else config
    extensions = configured_extensions(c, 'train_image_extensions' if training else 'val_image_extensions')
    depth_extensions = configured_extensions(c, 'depth_extensions')
    files = image_files(image_dir, extensions=extensions)
    depths = {}
    for path in Path(depth_dir).iterdir():
        if path.suffix.lower() in depth_extensions and path.is_file():
            depths.setdefault(path.stem, []).append(path)
    pairs = []
    for image in files:
        matches = depths.get(image.stem, [])
        if len(matches) != 1:
            raise ValueError(f'{image}: expected exactly one matching depth file {sorted(depth_extensions)} in {depth_dir}; found {matches}')
        pairs.append((image, matches[0]))
    return pairs


def image_files(folder, *, extensions=EXT):
    files = sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not files:
        raise ValueError(f'No measurement images ({sorted(extensions)}) in {folder}')
    return files


def real_image_files(c):
    files = image_files(c['real_dir'], extensions=configured_extensions(c, 'real_image_extensions'))
    if c.get('real_flat_correction'):
        refs = {Path(c[k]).expanduser().resolve() for k in ('real_dark_tiff', 'real_flat_tiff') if c.get(k)}
        files = [p for p in files if p.resolve() not in refs]
        if not files:
            raise ValueError(f"real_dir={c['real_dir']}: no scene images after excluding dark and flat TIFFs")
    return files


def train_depth_threshold(c):
    pct = c.get('min_train_depth_percent', 80.)
    if type(pct) not in (int, float) or not 0 <= pct <= 100:
        raise ValueError('min_train_depth_percent must be a percentage between 0 and 100')
    return pct


def keep_training_frame(info, threshold):
    return (info['supervised_pixels'] > 0 and
            (threshold == 0 or info.get('depth_in_range_percent', info.get('depth_in_range_lower_bound_percent', 0)) >= threshold))


def clip_training_depth(c):
    policy = c.get('train_depth_policy', 'ignore')
    if policy not in ('ignore', 'clip'):
        raise ValueError("train_depth_policy must be 'ignore' or 'clip'")
    if policy == 'clip' and c.get('training_input') != 'raw':
        raise ValueError("train_depth_policy='clip' requires training_input='raw'. "
                         "Prepared data no longer contains original out-of-range depths.")
    return policy == 'clip'


def clipped_target(depth, usable, near, far):
    # Zero, NaN, infinity and unusable detector values must never become endpoint labels.
    target = np.zeros(depth.shape, dtype=np.float32)
    np.clip(depth, near, far, out=target, where=usable)
    return target


def read_pair(image, depth, c, training=False, audit=None, *, for_optimization=False, endpoint_masks=None):
    """Use training geometry independently of training-only target clipping.

    Selection, audit and evaluation always count original in-range depth values.
    Only the optimizer may additionally supervise positive out-of-range depths.
    """
    clip = training and for_optimization and clip_training_depth(c)
    sensor_coordinates = tiled(c) or c.get('phase_arch') == 'fusion' or c.get('phase_require_full_sensor')
    sensor_meta = {} if sensor_coordinates else None
    y, valid = measurement(image, c, sensor_meta=sensor_meta, check_depth_range=clip)
    source_hw = y.shape
    z = read_array(depth).astype(np.float32, copy=False)
    if c['depth_scale'] != 1.:
        z = z * c['depth_scale']
    if audit is not None:
        from depth_audit import depth_counts
        audit.update(source=str(depth), original=depth_counts(z, c['depth_min'], c['depth_max']))
    target = c['expected_hw']
    if target is None and z.shape != source_hw:
        raise ValueError(f'expected_hw=None requires registered inputs. Measurement {image} has '
                         f'shape {source_hw}, depth {depth} has shape {z.shape}. '
                         'Use the matching depth_gt image from the same simulation.')
    if target is not None and not training and not c.get('resize_before_inference_crop', False):
        target = source_hw
    y, valid, z = resize_pair(y, valid, z, target)
    region, meta = center_region(source_hw, y.shape, c)
    if sensor_meta is not None:
        apply_sensor_crop(meta, sensor_meta, require_full=c.get('phase_require_full_sensor', False))
    target = z[region]
    measured = valid[region]
    positive = np.isfinite(target) & (target > 0)
    in_range = positive & (target >= c['depth_min']) & (target <= c['depth_max'])
    valid = measured & in_range
    inside = int(np.count_nonzero(in_range))
    supervised = int(np.count_nonzero(valid))
    pixels = target.size
    # Record causes before zero-filling. Avoid scanning/copying valid depths again.
    below = above = 0
    if inside != pixels:
        excluded = target[~in_range]
        below = int(np.count_nonzero((excluded > 0) & (excluded < c['depth_min'])))
        above = int(np.count_nonzero(np.isfinite(excluded) & (excluded > c['depth_max'])))
    meta.update(depth_in_range_percent=100 * inside / pixels, supervised_pixels=supervised,
                pixel_counts=dict(pixels=pixels, below=below, above=above,
                                  nonfinite_or_nonpositive=pixels-inside-below-above,
                                  invalid_measurement_in_range=inside-supervised, supervised=supervised))
    if audit is not None:
        audit.update(meta)
        audit.update(crop=depth_counts(target, c['depth_min'], c['depth_max']))
    if endpoint_masks is not None:
        # Optional test-only compact tags. Keep zero/NaN, detector holes and in-range GT out.
        tags = np.zeros(target.shape, dtype=np.int8)
        outside = positive & measured & ~in_range
        tags[outside & (target < c['depth_min'])] = -1
        tags[outside & (target > c['depth_max'])] = 1
        endpoint_masks['tags'] = tags
    if clip:
        valid = measured & positive
        count = int(np.count_nonzero(valid))
        meta.update(train_supervised_pixels=count, train_clipped_pixels=count-supervised)
        target = clipped_target(target, valid, c['depth_min'], c['depth_max'])
    elif supervised != pixels or not target.flags.writeable:
        target = np.where(valid, target, np.float32(0))
    return y[region], target, valid, meta
