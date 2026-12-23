"""Persist native frame eligibility only. Never cache measurements or target tensors."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from data import keep_training_frame, train_depth_threshold


def _signature(rows, c):
    keys = ('center_crop_hw', 'depth_min', 'depth_max', 'depth_scale', 'min_train_depth_percent',
            'sensor_hw', 'sim_origin_xy', 'black_level', 'white_level', 'gain', 'input_encoding',
            'phase_require_full_sensor')
    options = {k: c.get(k) for k in keys}
    h = hashlib.sha256(json.dumps([1, options], sort_keys=True).encode())
    for row in rows:
        for key in ('image', 'depth'):
            path = Path(row[key]).resolve()
            stat = path.stat()
            h.update(json.dumps([str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]).encode())
    return h.hexdigest()


def filter_entry(meta):
    return {k: meta[k] for k in ('depth_in_range_percent', 'supervised_pixels', 'pixel_counts')}


def load_train_filter(rows, c):
    """Use a whole-set hit or a whole-set recheck. Never bypass a detector calibration."""
    if not c.get('cache_train_filter', False) or c.get('sim_camera_profile'):
        return None, False
    key = _signature(rows, c)
    path = Path(c['output'])/'.train_filter'/f'{key}.json'
    if path.is_file():
        try:
            records = json.loads(path.read_text(encoding='utf8'))
            if isinstance(records, list) and len(records) == len(rows):
                entries = [filter_entry(item) for item in records]
                for entry in entries:
                    if (type(entry['supervised_pixels']) is not int or entry['supervised_pixels'] < 0
                            or not 0 <= entry['depth_in_range_percent'] <= 100):
                        raise ValueError('Invalid filter metadata')
                for row, info in zip(rows, entries):
                    row['_screen'] = info
                    row['_cached_screen'] = True
                return path, True
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return path, False


def save_train_filter(run, rows, c, path, reused):
    threshold = train_depth_threshold(c)
    records = [row['_screen'] for row in rows]
    rejected = []
    for row, info in zip(rows, records):
        if not keep_training_frame(info, threshold):
            reason = 'no_valid_pixels' if info['supervised_pixels'] == 0 else 'below_min_depth_percent'
            rejected.append(dict(image=str(row['image']), depth=str(row['depth']), reason=reason, **info))
    report = dict(candidates=len(rows), kept=len(rows)-len(rejected), skipped=len(rejected),
                  depth_range_m=[c['depth_min'], c['depth_max']], min_in_range_percent=threshold,
                  reused_cache=reused, rejected=rejected)
    (run/'train_filter.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(f"\n[filter] scanned={len(rows)} kept={report['kept']} skipped={len(rejected)} "
          f"threshold={threshold:g}%  {run/'train_filter.json'}", flush=True)
    if path is not None and not reused:
        try:
            if path.stem != _signature(rows, c):
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, mode='w', delete=False, encoding='utf8') as stream:
                json.dump(records, stream, allow_nan=False)
            Path(stream.name).replace(path)
        except OSError as exc:
            print(f'[filter] 无法保存可选缓存 {path}，本轮结果不受影响。{exc}', flush=True)
