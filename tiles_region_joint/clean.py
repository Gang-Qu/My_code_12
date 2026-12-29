"""Recover the linear clear source X for the optional training-only forward loss."""
from functools import lru_cache
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile


DEFAULTS = dict(clean_dir='', clean_mode='source', clean_resize_hw=None,
                clean_intensity_encoding='auto', clean_black_dn=0., clean_white_dn=None)


def _header(path):
    if path.suffix.lower() not in ('.tif', '.tiff'):
        raise ValueError(f'{path}: physical loss requires a linear floating-point measurement TIFF')
    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]
        if len(tf.pages) != 1 or len(page.shape) != 2 or page.dtype.kind != 'f':
            raise ValueError(f'{path}: physical loss expects one linear floating-point grayscale TIFF, '
                             'not camera_uint16 or a preview')
        meta = (tf.shaped_metadata or [{}])[0] or {}
        if meta.get('units', 'linear') != 'linear':
            raise ValueError(f'{path}: physical loss expects linear intensity, got units={meta["units"]!r}')
        optical = meta.get('optical_config_v1')
        if optical is not None and not isinstance(optical, dict):
            raise ValueError(f'{path}: invalid optical_config_v1 metadata')
        return tuple(page.shape), meta, optical


def optical_tags(image_path):
    """Simulator fingerprint, without decoding the measurement pixels a second time."""
    return _header(Path(image_path))[2]


@lru_cache(maxsize=4)
def _index(folder, mtime_ns):
    paths = {}
    suffixes = set(Image.registered_extensions()) | {'.tif', '.tiff', '.npy'}
    for p in folder.iterdir():
        if not p.name.startswith('._') and p.suffix.lower() in suffixes and p.is_file():
            paths.setdefault(p.stem.casefold(), []).append(p)
    return paths


@lru_cache(maxsize=2)
def _reader(root):
    # Reuse the exact TIFF/PNG/sRGB/alpha policy without changing sys.path.
    path = root / 'sensor_radiometry.py'
    if not path.is_file():
        raise FileNotFoundError(f'basis_root must point to psf_global_basis. Missing {path}')
    spec = importlib.util.spec_from_file_location('_tiles_source_radiometry', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_source


def _pair(hw, key):
    if not isinstance(hw,(tuple,list)) or len(hw)!=2 or any(type(n) is not int or n<=0 for n in hw):
        raise ValueError(f'{key} must be a pair of positive integers, got {hw!r}')
    return tuple(hw)


def _source(c, path, tags, sensor, hw, xy):
    if tags.get('source') == 'npy' and path.suffix.lower() != '.npy':
        raise ValueError(f'{path}: simulation used a linear NPY source. Use that file or clean_mode=aligned.')
    if tags.get('source') == 'raster' and path.suffix.lower() == '.npy':
        raise ValueError(f'{path}: simulation used a raster file. Use it or set clean_mode=aligned.')
    if path.suffix.lower() == '.npy':
        gray = np.load(path, allow_pickle=False)
        if gray.ndim != 2 or gray.dtype.kind != 'f':
            raise ValueError(f'{path}: expected a 2D linear floating-point source')
    else:
        source_cfg = dict(scene_intensity_encoding=tags.get('scene_intensity_encoding',c['clean_intensity_encoding']),
                          scene_source_black_dn=tags.get('scene_source_black_dn',c['clean_black_dn']),
                          scene_source_white_dn=tags.get('scene_source_white_dn',c['clean_white_dn']))
        gray = _reader(Path(c['basis_root']).expanduser().resolve())(path,source_cfg)
    resize = tags.get('scene_resize_hw',c['clean_resize_hw'])
    if resize is not None:
        size = _pair(resize,'scene_resize_hw or clean_resize_hw')
        if size != gray.shape:
            gray = np.asarray(Image.fromarray(np.asarray(gray,dtype=np.float32)).resize(
                size[::-1],Image.Resampling.BILINEAR))
    if gray.shape != hw:
        # Mirror field_scene._prepare_scene. A naive (input - target)//2 can
        # differ by one pixel for odd source, sensor and crop combinations.
        sh,sw = sensor
        h,w = hw
        if (('scene_center_crop_hw' in tags and tags['scene_center_crop_hw'] is None)
                or xy != ((sw-w)//2+1,(sh-h)//2+1) or h>gray.shape[0] or w>gray.shape[1]):
            raise ValueError(f'{path}: prepared source {gray.shape} does not match measurement {hw}. '
                             'Check the original scene_resize_hw or supply clean_mode=aligned.')
        top = xy[1]-1 - (sh-gray.shape[0])//2
        left = xy[0]-1 - (sw-gray.shape[1])//2
        gray = gray[top:top+h,left:left+w]
    return gray


def load_clean(c, image_path, frame):
    """Return HxW float32 in the same absolute ROI as read_input, without GT."""
    cfg = {**DEFAULTS, **c}
    if (cfg.get('input_encoding','linear')!='linear' or cfg.get('gain',1.)!=1.
            or cfg.get('black_level',0.)!=0. or cfg.get('white_level') is not None
            or cfg.get('sim_camera_profile')):
        raise ValueError('Physical loss needs unscaled linear TIFFs. Set input_encoding=linear, '
                         'gain=1, black_level=0, white_level=None and empty sim_camera_profile.')
    if not cfg['clean_dir'] or not Path(cfg['clean_dir']).expanduser().is_dir():
        raise FileNotFoundError(f"Set clean_dir to the clear source directory, got {cfg['clean_dir']!r}")
    folder = Path(cfg['clean_dir']).expanduser().resolve()
    measurement = Path(image_path)
    paths = _index(folder,folder.stat().st_mtime_ns).get(measurement.stem.casefold(),[])
    if len(paths)!=1:
        raise ValueError(f'clean_dir={folder}: expected exactly one source named {measurement.stem}.*, '
                         f'got {len(paths)}: {[p.name for p in paths]}')
    path = paths[0]
    if path.samefile(measurement) or (cfg.get('train_depth') and
                                    folder==Path(cfg['train_depth']).expanduser().resolve()):
        raise ValueError(f'{path}: clean_dir must supply the clear intensity, not the measurement or GT')
    hw, meta, optical = _header(measurement)
    tags = optical or {}
    sensor = tuple(frame['sensor_hw'])
    h,w = frame['y'].shape
    top, left = (hw[0]-h)//2, (hw[1]-w)//2
    y,x = frame['origin_yx']
    xy = (int(x-left+1),int(y-top+1))
    if min(top,left)<0 or min(xy)<1 or xy[0]+hw[1]-1>sensor[1] or xy[1]+hw[0]-1>sensor[0]:
        raise ValueError(f'{measurement}: invalid frame ROI relative to sensor_hw={sensor}')
    checks = [(meta,'sensor_hw',sensor),(meta,'origin_xy',xy),
              (tags,'sensor_hw',sensor),(tags,'scene_origin_xy',xy),(tags,'scene_center_crop_hw',hw)]
    if tags.get('scene_center_crop_hw') is not None:
        center = ((sensor[1]-hw[1])//2+1,(sensor[0]-hw[0])//2+1)
        if center!=xy:
            raise ValueError(f'{measurement}: scene_center_crop_hw conflicts with origin_xy={xy}')
    if cfg['clean_mode']=='aligned':
        if path.suffix.lower()=='.npy':
            gray = np.load(path,allow_pickle=False)
        else:
            _, source_meta, fingerprint = _header(path)
            if fingerprint is not None:
                raise ValueError(f'{path}: clean_dir contains a simulated measurement')
            checks.extend([(source_meta,'origin_xy',xy),(source_meta,'sensor_hw',sensor)])
            gray = tifffile.imread(path)
        if gray.ndim!=2 or gray.dtype.kind!='f':
            raise ValueError(f'{path}: aligned input must be single-channel floating point')
    elif cfg['clean_mode']=='source':
        gray = _source(cfg,path,tags,sensor,hw,xy)
    else:
        raise ValueError('clean_mode must be source or aligned')
    for record,key,expected in checks:
        if record.get(key) is not None and _pair(record[key],key)!=expected:
            raise ValueError(f'{path}: {key}={record[key]} conflicts with {measurement} geometry {expected}')
    if gray.shape!=hw:
        raise ValueError(f'{path}: clear source shape {gray.shape} must match measurement {hw} before training crop')
    image = np.ascontiguousarray(gray[top:top+h,left:left+w],dtype=np.float32)
    if not np.isfinite(image).all() or image.min()<0:
        raise ValueError(f'{path}: negative or nonfinite clear source intensity in selected ROI')
    if not image.flags.writeable:
        image = image.copy()
    return image
