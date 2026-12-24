"""Independent renders of the same geometry, used only for training."""
import filecmp
from pathlib import Path

import numpy as np

from data import clip_training_depth, paired_files, read_array, read_pair
from settings import tiled
from tile_input import is_mapped_frame, mapped_training_frame


def _identity(path):
    path = Path(path)
    stat = path.stat()
    return (stat.st_dev, stat.st_ino) if stat.st_ino else path.resolve()


def prepare_texture_pairs(rows, pairs, c):
    """Attach alternate train files by stem. Caller also checks validation content hashes."""
    image_dir, depth_dir = c.get('psf_texture_y'), c.get('psf_texture_depth')
    if not image_dir and not depth_dir:
        return []
    if not image_dir or not depth_dir:
        raise ValueError('Provide both psf_texture_y and psf_texture_depth for paired textures')
    if not tiled(c) or c.get('training_input') != 'raw' or c.get('expected_hw') is not None:
        raise ValueError("Texture pairs require spatial_mode='tiles', training_input='raw', expected_hw=None")
    for key in ('psf_texture_y', 'psf_texture_depth'):
        if not Path(c[key]).is_dir():
            raise ValueError(f'{key} is not a directory: {c[key]}')
    by_stem = {}
    for image, depth in paired_files(image_dir, depth_dir, training=True, config=c):
        if image.stem in by_stem:
            raise ValueError(f'Duplicate psf_texture_y stem: {image.stem}')
        by_stem[image.stem] = dict(image=image, depth=depth)
    validation = {_identity(path) for pair in pairs for path in pair}
    originals = {_identity(row['image']) for row in rows}
    labels = {_identity(row['depth']) for row in rows}
    alternate = []
    seen = set()
    for row in rows:
        stem = Path(row['image']).stem
        if stem not in by_stem:
            raise ValueError(f'Missing psf_texture_y measurement for {stem!r} in {image_dir}')
        other = by_stem[stem]
        key = _identity(other['image'])
        if key in originals or key in seen:
            raise ValueError(f'psf_texture_y must supply distinct alternate renders: {other["image"]}')
        label = _identity(other['depth'])
        if key in labels or key == label or label in originals:
            raise ValueError(f'Texture pair {stem!r} mixes measurement and depth paths')
        if key in validation or label in validation:
            raise ValueError(f'Texture pair {stem!r} reuses a validation file')
        seen.add(key)
        alternate.append(other)
    for row, other in zip(rows, alternate):
        row['texture_pair'] = other
    return alternate


def _depth_samples(row, frame, meta, regions, c):
    """Recover the metric values before clipping or measurement masking."""
    if frame is not None and is_mapped_frame(frame):
        raw = frame[1].values
    else:
        top, left = meta['crop_origin_yx']
        h, w = meta['hw']
        raw = read_array(row['depth'])[top:top+h, left:left+w]
    z = np.stack([raw[r] for r in regions]).astype(np.float32, copy=False)
    if c['depth_scale'] != 1.:
        z *= c['depth_scale']
    good = np.isfinite(z) & (z > 0)
    if not clip_training_depth(c):
        good &= (z >= c['depth_min']) & (z <= c['depth_max'])
    return z, good


def read_texture_tiles(row, c, measurement, gt, valid, meta):
    """Return alternate measurements and a joint mask on the exact sampled sensor windows.

    Compare metric truth on jointly supervised pixels before evaluating consistency.
    No generated measurement, secondary depth or mask is required for inference.
    """
    other = row['texture_pair']
    frame = mapped_training_frame(other, c) if c.get('tile_mmap') else None
    if frame is None:
        frame = read_pair(other['image'], other['depth'], c, training=True, for_optimization=True)
    y, z, mask, info = frame
    for key in ('sensor_hw', 'sensor_origin_yx', 'hw'):
        if tuple(info[key]) != tuple(meta[key]):
            raise ValueError(f'{other["image"]}: texture pair {key}={info[key]} differs from {meta[key]}')
    n, h, w = measurement.shape
    origins = meta['window_origins_yx']
    if len(origins) != n or gt.shape != measurement.shape or valid.shape != measurement.shape:
        raise ValueError('Texture pairs expect matching [B,H,W] measurements, depth, masks and B origins')
    oy, ox = info['sensor_origin_yx']
    regions = []
    for py, px in origins:
        r, s = py-oy, px-ox
        if not (0 <= r <= info['hw'][0]-h and 0 <= s <= info['hw'][1]-w):
            raise ValueError(f'{other["image"]}: window at {(py, px)} outside paired ROI')
        regions.append(np.s_[r:r+h, s:s+w])
    pixels, depths, usable = (np.stack([plane[r] for r in regions]) for plane in (y, z, mask))
    joint = valid & usable
    # Two distinct far depths (e.g. 12 and 20 m) can both train as 9 m.
    # Compare the original pixel values when a shared endpoint can hide a mismatch.
    check_bounds = (clip_training_depth(c) and Path(row['depth']) != Path(other['depth'])
                    and np.any(joint & ((gt == c['depth_min']) | (gt == c['depth_max']))))
    if check_bounds or not np.array_equal(valid, usable):
        gt, primary_mask = _depth_samples(row, meta.get('source_frame'), meta, regions, c)
        depths, other_mask = _depth_samples(other, frame, info, regions, c)
        if not np.array_equal(primary_mask, other_mask):
            raise ValueError(f'{other["depth"]}: texture pair depth validity differs from {row["depth"]}')
    if not joint.any():
        raise ValueError(f'{other["image"]}: no jointly valid pixels for paired textures')
    mismatch = joint & (depths != gt)
    if mismatch.any():
        i, r, s = np.unravel_index(mismatch.argmax(), mismatch.shape)
        spot = origins[i][0] + r, origins[i][1] + s
        raise ValueError(f'{other["depth"]}: texture pair depth mismatch at sensor yx={spot}, '
                         f'{depths[i,r,s]} m vs {gt[i,r,s]} m in {row["depth"]}')
    # A matching patch alone can be a common flat background. Check the whole
    # file for an accidental copy only if the sampled pixel arrays match.
    if np.array_equal(pixels, measurement) and filecmp.cmp(other['image'], row['image'], shallow=False):
        raise ValueError(f'{other["image"]}: psf_texture_y duplicates {row["image"]}')
    return pixels, joint
