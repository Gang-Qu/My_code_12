"""Read native float32 TIFF windows using contiguous row bands or read-only mappings."""
from pathlib import Path

import numpy as np
import tifffile

from camera_input import sensor_geometry
from data import (TIFF_EXT, apply_sensor_crop, center_region, check_clip_depth_range,
                  clip_training_depth, clipped_target)
from settings import tiled


class _BandPlane:
    """Cache disjoint full-width row runs for one TIFF and one frame lifetime."""
    def __init__(self, path, dtype, offset, shape):
        self.path, self.dtype, self.offset = path, np.dtype(dtype), int(offset)
        self.width = shape[1]
        self.shape = shape
        self.top = self.left = 0
        self._bands = {}
        self.read_bytes = self.read_calls = 0

    def crop(self, region):
        rows, cols = region
        self.top, self.left = rows.start, cols.start
        self.shape = rows.stop - self.top, cols.stop - self.left

    def _read(self, start, stop):
        # One sequential transfer per missing run. No seek or page fault per
        # tile row, and no open file handle retained across batches on Windows.
        values = np.empty((stop - start, self.width), dtype=self.dtype)
        with self.path.open('rb') as stream:
            stream.seek(self.offset + (self.top + start) * self.width * self.dtype.itemsize)
            if stream.readinto(values) != values.nbytes:
                raise OSError(f'Short TIFF read {self.path} at rows [{self.top+start}, {self.top+stop})')
        self.read_bytes += values.nbytes
        self.read_calls += 1
        values.flags.writeable = False
        self._bands[start] = values[:, self.left:self.left+self.shape[1]]
        return self._bands[start]

    def __getitem__(self, region):
        # training_windows asks for rectangles, full rows, or one valid row.
        rows, cols = region if isinstance(region, tuple) else (region, slice(None))
        single = isinstance(rows, (int, np.integer))
        if single:
            start = int(rows)
            if not 0 <= start < self.shape[0]:
                raise IndexError(start)
            stop = start + 1
        else:
            start, stop, step = rows.indices(self.shape[0])
            if step != 1:
                raise ValueError('Training bands require contiguous rows')
        if start >= stop:
            return np.empty((0, self.shape[1]), dtype=self.dtype)[:, cols]
        parts = []
        for first in sorted(self._bands):
            block = self._bands[first]
            end = first + len(block)
            if end <= start:
                continue
            if start >= stop or first >= stop:
                break
            if first > start:
                parts.append(self._read(start, first)[:, cols])
                start = first
            parts.append(block[start-first:min(stop, end)-first, cols])
            start = min(stop, end)
        if start < stop:
            parts.append(self._read(start, stop)[:, cols])
        result = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        return result[0] if single else result


def _map_plane(path, units, mode):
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
        if mode == 'bands':
            return _BandPlane(path, tif.byteorder + 'f4', page.dataoffsets[0], page.shape), tags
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
        self.clip = clip_training_depth(c)

    def __getitem__(self, region):
        z = self.z[region]
        usable = np.isfinite(self.y[region]) & np.isfinite(z) & (z > 0)
        return usable if self.clip else usable & (z >= self.near) & (z <= self.far)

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
        if self.valid is not None and self.valid.clip:
            return clipped_target(a, keep, self.valid.near, self.valid.far)
        return np.where(keep, a, np.float32(0))


def is_mapped_frame(frame):
    """Both window readers need the full reader for whole-frame previews."""
    return isinstance(frame[0], _Samples)


def tile_read_stats(frame):
    """Per-frame cumulative pixel reads, excluding headers and full previews.

    Count requested bytes from both files, not physical I/O through the OS cache.
    Mapped pages and codec buffers have no reliable read counts here.
    """
    if not is_mapped_frame(frame):
        return dict(mode='full', read_bytes=None, read_calls=None)
    y, z = frame[0].values, frame[1].values
    if not isinstance(y, _BandPlane):
        return dict(mode='mmap', read_bytes=None, read_calls=None)
    return dict(mode='bands', read_bytes=y.read_bytes + z.read_bytes,
                read_calls=y.read_calls + z.read_calls)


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
    mode = c.get('tile_read_mode', 'mmap')
    if mode not in ('mmap', 'bands'):
        raise ValueError("tile_read_mode must be 'mmap' or 'bands'")
    measurement = _map_plane(row['image'], 'linear', mode)
    if measurement is None:
        return None
    depth = _map_plane(row['depth'], 'm', mode)
    if depth is None or measurement[0].shape != depth[0].shape:
        return None
    y, tags = measurement
    z, _ = depth
    sensor_meta = sensor_geometry(row['image'], y.shape, c, tags, real=False)
    region, meta = center_region(y.shape, y.shape, c)
    apply_sensor_crop(meta, sensor_meta, require_full=c.get('phase_require_full_sensor', False))
    if mode == 'bands':
        y.crop(region)
        z.crop(region)
    else:
        y, z = y[region], z[region]
    valid = _ValidWindows(y, z, c)
    if valid.clip:
        check_clip_depth_range(row['image'], tags, c)
    return _Samples(y), _Samples(z, valid), valid, meta
