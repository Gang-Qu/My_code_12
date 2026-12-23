"""Read only selected native training windows from directly mappable float32 TIFFs."""
from pathlib import Path

import numpy as np
import tifffile

from camera_input import sensor_geometry
from data import TIFF_EXT, apply_sensor_crop, center_region
from settings import tiled


def _map_plane(path, units):
    path = Path(path)
    if path.suffix.lower() not in TIFF_EXT:
        return None
    with tifffile.TiffFile(path) as tif:
        if len(tif.pages) != 1:
            return None
        page = tif.pages[0]
        tags = (tif.shaped_metadata or [{}])[0] or {}
        if (len(page.shape) != 2 or page.dtype != np.float32 or not page.is_memmappable
                or page.photometric.name != 'MINISBLACK' or tags.get('units') not in (None, units)):
            return None
        # is_memmappable guarantees a contiguous, uncompressed pixel array.
        # Explicit read-only access avoids tifffile.memmap's writable default.
        try:
            a = np.memmap(path, dtype=tif.byteorder + 'f4', mode='r',
                          offset=page.dataoffsets[0], shape=page.shape)
        except (OSError, ValueError, MemoryError, OverflowError):
            return None
    return a, tags


class _ValidWindows:
    """Provide the validity operations used by training_windows without a frame-sized mask."""
    dtype = np.dtype(bool)
    ndim = 2

    def __init__(self, y, z, c):
        self.y, self.z = y, z
        self.shape = z.shape
        self.near, self.far = c['depth_min'], c['depth_max']

    def __getitem__(self, region):
        z = self.z[region]
        return np.isfinite(self.y[region]) & np.isfinite(z) & (z >= self.near) & (z <= self.far) & (z > 0)

    def any(self, axis):
        # Sparse fallback in training_windows asks which rows contain valid pixels.
        if axis != 1:
            raise ValueError('Window validity reduction supports axis=1 only')
        return np.concatenate([self[start:start+128].any(axis=1)
                               for start in range(0, self.shape[0], 128)])


class _Samples:
    def __init__(self, values, valid=None):
        self.values, self.valid = values, valid

    def __getitem__(self, region):
        a = self.values[region]
        keep = np.isfinite(a) if self.valid is None else self.valid[region]
        return np.where(keep, a, np.float32(0))


def is_mapped_frame(frame):
    return isinstance(frame[0], _Samples)


def mapped_training_frame(row, c):
    """Called only for frames that passed the original whole-frame depth filter.

    These views are for optimization_batches only. Audits, previews, evaluation
    and global supervision need complete arrays and use the existing reader.
    Return None for any input requiring decoding or conversion by read_pair.
    """
    if (not tiled(c) or c.get('training_input') != 'raw' or c.get('use_global_depth')
            or c.get('expected_hw') is not None or c.get('sim_camera_profile')
            or c.get('input_encoding') != 'linear' or c.get('gain') != 1.
            or c.get('black_level') != 0. or c.get('white_level') is not None
            or c.get('depth_scale') != 1.):
        return None
    measurement = _map_plane(row['image'], 'linear')
    if measurement is None:
        return None
    depth = _map_plane(row['depth'], 'm')
    if depth is None or measurement[0].shape != depth[0].shape:
        return None
    y, tags = measurement
    z, _ = depth
    sensor_meta = sensor_geometry(row['image'], y.shape, c, tags, real=False)
    region, meta = center_region(y.shape, y.shape, c)
    apply_sensor_crop(meta, sensor_meta, require_full=c.get('phase_require_full_sensor', False))
    y, z = y[region], z[region]
    valid = _ValidWindows(y, z, c)
    return _Samples(y), _Samples(z, valid), valid, meta
