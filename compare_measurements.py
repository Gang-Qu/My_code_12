"""Compare unpaired simulation and real measurements before DA standardization.

Edit COMPARE, then run this file directly. No checkpoint, labels or GPU required.
"""
import csv
from datetime import datetime
import json
from pathlib import Path
import warnings

import numpy as np

from camera_input import flat_references, profile_for
from data import (apply_sensor_crop, center_region, configured_extensions, image_files,
                  measurement, read_array, real_image_files, resize_measurement)
from reconstruct_real import REAL_FLAT
from settings import SETTINGS, tiled

# 可以直接修改此处的路径。保留 SETTINGS[...] 时沿用 settings.py。
COMPARE = dict(
    SETTINGS,
    **REAL_FLAT,
    sim_dir=SETTINGS['train_y'],           # 线性仿真目录，或带 DN 标签的 camera_uint16
    real_dir=SETTINGS['real_dir'],          # 原始实拍 TIFF，不要混入暗场/白纸
    sim_camera_profile=SETTINGS['sim_camera_profile'],    # 线性留空，DN 填生成时的 JSON
    real_camera_profile=SETTINGS['real_camera_profile'],  # 有 JSON 时同时比较不开启标定
    real_black_dn=SETTINGS['real_black_dn'],             # 无 JSON 时可成对设置黑电平与比例
    real_dn_per_unit=SETTINGS['real_dn_per_unit'],
    real_white_dn=SETTINGS['real_white_dn'],
    output_dir=Path(SETTINGS['output']) / 'measurement_comparison',
    max_files_per_group=None,              # None 全部，正整数在有序文件中等间隔取样
)
PERCENTILES = (1, 5, 50, 95, 99)
METRICS = ('min', 'mean', 'std', 'max', 'p1', 'p5', 'p50', 'p95', 'p99',
           'negative_fraction', 'ge_one_fraction', 'center_mean', 'edge_mean', 'edge_minus_center')


def _stats(y, keep):
    # A single frame at a time. No concatenation of 20 MP frames or quantile sampling.
    mask = keep if keep is not None else True
    v = y[keep] if keep is not None else y.ravel()
    if not v.size:
        return dict.fromkeys(METRICS)
    h, w = y.shape
    ry = abs(2 * (np.arange(h) + .5) / h - 1)
    rx = abs(2 * (np.arange(w) + .5) / w - 1)

    def avg(region):
        idx = region & mask
        return float(y.mean(where=idx, dtype=np.float64)) if idx.any() else None

    center = avg((ry[:, None] < .4) & (rx < .4))
    edge = avg((ry[:, None] >= .8) | (rx >= .8))
    result = dict(min=float(v.min()), mean=float(v.mean(dtype=np.float64)),
                  std=float(v.std(dtype=np.float64)), max=float(v.max()),
                  negative_fraction=float(np.count_nonzero(v < 0) / v.size),
                  ge_one_fraction=float(np.count_nonzero(v >= 1) / v.size),
                  center_mean=center, edge_mean=edge,
                  edge_minus_center=None if center is None or edge is None else edge-center)
    # Only reorder an owned copy, never the input image.
    q = np.percentile(v, PERCENTILES, overwrite_input=keep is not None)
    result.update({f'p{p}': float(x) for p, x in zip(PERCENTILES, q)})
    return result


def _read(path, c, real):
    sensor = {} if tiled(c) or c.get('phase_require_full_sensor') else None
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*no real_camera_profile, using legacy.*')
        y, ok = measurement(path, c, real=real, sensor_meta=sensor)
    source = y.shape
    if not real or c.get('resize_before_inference_crop'):
        y, ok = resize_measurement(y, ok, c.get('expected_hw'))
    region, meta = center_region(source, y.shape, c)
    if sensor is not None:
        apply_sensor_crop(meta, sensor, require_full=c.get('phase_require_full_sensor', False))
    return y[region], ok[region]


def _raw(path, white):
    tags = {}
    raw = read_array(path, sensor_tags=tags)
    is_dn = tags.get('units') == 'DN'
    if raw.ndim != 2 or tags.get('units') in ('linear', 'preview', 'm'):
        raise ValueError(f'{path}: real_dir expects a single raw sensor plane in DN')
    # Saturation describes the original file, before repair, resize or center crop.
    if raw.dtype != np.uint16 and not is_dn and not (
            raw.dtype.kind == 'f' and np.nanmax(raw) > 1):
        raise ValueError(f'{path}: expected uint16 or floating raw DN in real_dir, got {raw.dtype}')
    finite = np.isfinite(raw)
    n = int(finite.sum())
    if not n:
        raise ValueError(f'{path}: no finite raw measurements')
    sat = int(np.count_nonzero(finite & (raw >= white)))
    return is_dn, dict(raw_finite_pixels=n, raw_white_dn=white, raw_saturated_pixels=sat,
                       raw_saturated_fraction=sat/n)


def _modes(c):
    if c.get('real_flat_correction', False) is not False:
        dark, _ = flat_references(c)
        info = dict(white_dn=float(c['real_white_dn']), gain_source='dark_flat_ratio',
                    dark_tiff=str(c['real_dark_tiff']), flat_tiff=str(c['real_flat_tiff']))
        legacy = dict(c, real_flat_correction=False, real_camera_profile='', real_black_dn=None,
                      real_dn_per_unit=None, sensor_hw=c.get('sensor_hw') or list(dark.shape))
        return {'real_legacy': legacy, 'real_flat': c}, info
    profile = c.get('real_camera_profile')
    manual = [c.get('real_black_dn'), c.get('real_dn_per_unit')]
    if any(v is not None for v in manual) and (profile or None in manual):
        raise ValueError('Use real_camera_profile alone or supply both real_black_dn and real_dn_per_unit')
    info = dict(white_dn=float(c['real_white_dn']), gain_source=None, use_empirical_flat=False)
    legacy = dict(c, real_camera_profile='', real_black_dn=None, real_dn_per_unit=None)
    modes = {'real_legacy': legacy}
    if profile:
        p, hw, _, _, digest = profile_for(profile)
        info.update(black_dn=float(p['scene_camera_black_dn']), gain=float(p['scene_camera_dn_per_unit']),
                    white_dn=float(p['scene_camera_white_dn']), gain_source=p.get('gain_source', 'profile'),
                    use_empirical_flat=bool(p.get('use_empirical_flat')), profile_sha256=digest)
        if hw and not legacy.get('sensor_hw'):
            legacy['sensor_hw'] = list(hw)
        modes['real_profile'] = c
    elif manual[0] is not None:
        info.update(black_dn=float(manual[0]), gain=float(manual[1]), gain_source='manual')
        modes['real_manual'] = c
    if not 0 < info['white_dn'] <= 65535:
        raise ValueError('Check real_white_dn or scene_camera_white_dn')
    return modes, info


def _summarize(rows, detector):
    groups = {}
    for mode in dict.fromkeys(r['mode'] for r in rows):
        group = groups[mode] = {}
        for subset in ('all', 'usable'):
            data = [r for r in rows if r['mode'] == mode and r['subset'] == subset]
            stats = {}
            for key in (*METRICS, 'usable_fraction', 'raw_saturated_fraction'):
                values = [r[key] for r in data if r[key] is not None]
                stats[key] = float(np.median(values)) if values else None
            group[subset] = dict(files=len(data), pixels=sum(r['pixels'] for r in data),
                                 nonempty_files=sum(r['pixels'] > 0 for r in data),
                                 median_of_files=stats)
    sim95 = groups['simulation']['usable']['median_of_files']['p95']
    for mode, group in groups.items():
        if mode == 'simulation':
            continue
        p95 = group['usable']['median_of_files']['p95']
        if p95 is not None and p95 > 0 and sim95 is not None and sim95 > 0:
            group['usable_p95_ratio_to_sim'] = p95/sim95
            if mode in ('real_profile', 'real_manual'):
                group['trial_dn_per_unit_unpaired'] = detector['gain'] * p95/sim95
    return groups


def _plot(groups, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 4.5), constrained_layout=True)
    ax, bars = fig.subplots(1, 2)
    x = np.arange(len(groups))
    for mode, group in groups.items():
        s = group['all']['median_of_files']
        ax.plot(PERCENTILES, [s[f'p{p}'] for p in PERCENTILES], marker='o', label=mode)
    ax.set(xlabel='Percentile', ylabel='Decoded intensity', title='Input quantiles')
    ax.grid(alpha=.25)
    ax.legend()
    for offset, key, label in ((-.17, 'negative_fraction', 'Below zero'),
                               (.17, 'ge_one_fraction', 'At or above one')):
        values = [100*g['all']['median_of_files'][key] for g in groups.values()]
        bars.bar(x+offset, values, width=.34, label=label)
    bars.set_xticks(x, groups.keys(), rotation=12)
    bars.set(ylabel='Pixels (%)', title='Outside preview range')
    bars.legend()
    fig.suptitle('All decoded pixels   /   median of per-frame statistics')
    fig.savefig(path, dpi=150)


def run(c=COMPARE):
    modes, detector = _modes(c)
    limit = c.get('max_files_per_group')
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError('max_files_per_group must be None or a positive integer')
    folder = Path(c['output_dir']) / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for real, key, ext in ((False, 'sim_dir', 'train_image_extensions'),
                           (True, 'real_dir', 'real_image_extensions')):
        files = real_image_files(c) if real else image_files(c[key], extensions=configured_extensions(c, ext))
        if limit and len(files) > limit:
            files = [files[i] for i in np.linspace(0, len(files)-1, limit, dtype=int)]
        for i, path in enumerate(files, 1):
            print(f'[{key}] {i}/{len(files)} {path.name}', flush=True)
            raw = dict.fromkeys(('raw_finite_pixels', 'raw_white_dn', 'raw_saturated_pixels', 'raw_saturated_fraction'))
            tagged = False
            if real:
                tagged, raw = _raw(path, detector['white_dn'])
                if tagged and len(modes) == 1:
                    raise ValueError(f'{path}: tagged DN needs real_camera_profile or manual DN calibration')
            for mode, cfg in (modes if real else {'simulation': c}).items():
                if tagged and mode == 'real_legacy':
                    continue  # The model rejects legacy scaling of tagged camera data.
                y, ok = _read(path, cfg, real)
                n = int(ok.sum())
                all_stats = _stats(y, None)
                for subset, count in (('all', y.size), ('usable', n)):
                    stats = all_stats if count == y.size else _stats(y, ok)
                    rows.append(dict(mode=mode, file=str(path), subset=subset, pixels=count,
                                     height=y.shape[0], width=y.shape[1], usable_fraction=n/y.size,
                                     **raw, **stats))
                print(f"  {mode}  P50={all_stats['p50']:.5g}  P95={all_stats['p95']:.5g}  "
                      f">=1={all_stats['ge_one_fraction']:.2%}  usable={n/y.size:.2%}", flush=True)
                del y, ok
    groups = _summarize(rows, detector)
    with (folder/'per_file.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        groups=groups, real_detector=detector,
        sim_camera_profile=str(c['sim_camera_profile'] or ''),
        real_camera_profile='' if c.get('real_flat_correction') else str(c['real_camera_profile'] or ''),
        notes=[
            '每张图单独统计，再对每个指标取各非空图的中位数。所有 fraction 为 0 到 1。',
            'all 是 DA 标准化前的全体测量值。usable 仅计读取器有效像素，不涉及深度真值。legacy 仅排除非有限值。',
            'raw_saturated_fraction 对完整原始实拍文件统计 DN 达白电平的比例，与预览 >=1 不同。',
            'center 为输入区域中心宽高各 40%，edge 为四周各 10%。场景内容不同也会造成中心边缘差异。',
            'trial_dn_per_unit_unpaired 是当前 G 乘以实拍/仿真有效 P95 比，仅供相近场景排查。不能代替配准标定，不会修改配置。'])
    (folder/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                       encoding='utf-8')
    _plot(groups, folder/'distributions.png')
    print(f'Saved {folder}', flush=True)
    return folder


if __name__ == '__main__':
    run()
