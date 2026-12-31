"""Native TIFF pairs and sensor coordinates, with train-only endpoint labels."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tifffile

from data import TIFF_EXT, check_clip_depth_range, clipped_target
from phase_guided_tiles.inputs import read_input


def read_frame(c, split, pair, *, optimize=False):
    if split not in ('train', 'sim', 'real') or (optimize and split != 'train'):
        raise ValueError(f'Unexpected split={split!r} for optimize={optimize}')
    clip = optimize and c['train_depth_policy'] == 'clip'
    endpoints = split == 'sim' and c.get('report_test_endpoints',False)
    options = c
    if clip:
        if pair[0].suffix.lower() in TIFF_EXT:
            with tifffile.TiffFile(pair[0]) as tif:
                check_clip_depth_range(pair[0], (tif.shaped_metadata or [{}])[0] or {}, c)
    if clip or endpoints:
        # Read all usable positive finite labels once. Never clip NaN or zero into supervision.
        limits = np.finfo(np.float32)
        options = dict(c, depth_min=limits.tiny, depth_max=limits.max)
    frame = read_input(options, 'real' if split == 'real' else 'sim', pair)
    original = frame['measurement_valid'] if split == 'real' else frame['valid']
    if clip or endpoints:
        z = frame['gt']
        near, far = c['depth_min'], c['depth_max']
        original = original & (z >= near) & (z <= far)
        if clip:
            frame['gt'] = clipped_target(z, frame['valid'], near, far)
        else:
            tags = np.zeros(z.shape,dtype=np.int8)
            tags[frame['valid'] & (z < near)] = -1
            tags[frame['valid'] & (z > far)] = 1
            frame.update(endpoint_tags=tags,valid=original,gt=np.where(original,z,np.float32(0)))
    frame['coverage_percent'] = 100. * float(original.mean())
    return frame


def training_frames(c, pairs, order):
    """Keep at most one frame prefetched on the host. Surface errors with their real traceback."""
    def read(index):
        return read_frame(c, 'train', pairs[index], optimize=True)
    if not c['train_prefetch']:
        for index in order:
            yield index, read(index)
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(read, order[0]) if order else None
        for i, index in enumerate(order):
            frame = pending.result()
            pending = pool.submit(read, order[i+1]) if i+1 < len(order) else None
            yield index, frame
            del frame
