"""Compare three native TIFF readers on the same training crops, without a GPU."""
from collections import Counter
from statistics import median
from time import perf_counter

import numpy as np

from data import keep_training_frame, train_depth_threshold
from settings import SETTINGS, tiled, validate_spatial
from tile_input import tile_read_stats
from train import training_records, training_frames, optimization_batches


SAMPLE_PAIRS = 6         # 有效帧数，建议取 3 的倍数，让三种方法轮流先读
MAX_ATTEMPTS = 15        # 最多读取多少组文件，避免因筛选遍历全部数据
MODES = ('full', 'mmap', 'bands')


def _measure(rows, idx, c, mode):
    cfg = dict(c, tile_mmap=(mode != 'full'),
               tile_read_mode='mmap' if mode == 'full' else mode)
    start = perf_counter()
    item = next(training_frames(rows, [idx], cfg, raw=True, filter_frame=False, threshold=0))
    batch = next(optimization_batches([item], cfg, epoch=2), None)
    elapsed = perf_counter() - start
    source = item[1]
    stats = dict(tile_read_stats(source), seconds=elapsed)
    if mode == 'full':
        stats['eligible'] = keep_training_frame(source[3], train_depth_threshold(c))
    if batch is None:
        return stats, None
    y, z, valid, meta = batch[1]
    return stats, (meta['window_origins_yx'], meta['sensor_hw'], y, z, valid)


def benchmark(c, sample_pairs=SAMPLE_PAIRS, max_attempts=MAX_ATTEMPTS):
    if not tiled(c) or c.get('training_input') != 'raw':
        raise ValueError("此测试要求 spatial_mode='tiles' 和 training_input='raw'")
    if not 1 <= sample_pairs <= max_attempts:
        raise ValueError("要求 1 <= SAMPLE_PAIRS <= MAX_ATTEMPTS")
    validate_spatial(c, training=True)
    cfg = dict(c, train_prefetch=False, train_batches_per_frame=1, psf_texture_weight=0.)
    rows, _ = training_records(cfg)
    indices = np.random.default_rng(c['seed']).permutation(len(rows))[:max_attempts]
    print(f"共 {len(rows)} 对文件，最多抽查 {len(indices)} 对，每帧取一批。"
          "计时包含打开文件、读取、选窗与组批，不含模型、预取与一致性检查。", flush=True)
    results = {mode: [] for mode in MODES}
    for attempt, idx in enumerate(indices, 1):
        # Rotate on retained samples, since the second and third readers may hit the OS cache.
        shift = len(results['full']) % len(MODES)
        order = MODES[shift:] + MODES[:shift]
        name = rows[idx]['image'].name
        print(f'[{attempt}/{len(indices)}] {name}', flush=True)
        stats, data = {}, {}
        for mode in order:
            info, data[mode] = _measure(rows, int(idx), cfg, mode)
            stats[mode] = info
            info['first'] = mode == order[0]
            detail = (f"  {info['read_calls']} 次读取 {info['read_bytes']/2**20:.2f} MiB"
                      if info['mode'] == 'bands' else '')
            print(f"  {mode} -> {info['mode']} {info['seconds']*1e3:.1f} ms{detail}", flush=True)
            if mode == 'full' and not info['eligible']:
                break
        if not stats['full']['eligible']:
            print('  不满足当前深度筛选条件，跳过。', flush=True)
            continue
        if any(batch is None for batch in data.values()):
            raise AssertionError(f'FAIL {name} 合格帧未返回有效窗口')
        for mode in ('mmap', 'bands'):
            for key, actual, ref in zip(('origins', 'sensor_hw', 'measurement', 'depth', 'valid'),
                                        data[mode], data['full']):
                np.testing.assert_array_equal(actual, ref, err_msg=f'FAIL {name} {mode} {key}')
        for mode in MODES:
            results[mode].append(stats[mode])
        print('  PASS 坐标、测量值、深度和掩膜逐值一致。', flush=True)
        if len(results['full']) >= sample_pairs:
            break
    if not results['full']:
        raise ValueError("抽查范围没有合格帧，请核对深度范围、单位和 min_train_depth_percent")
    print('各方法轮流首读，首读仍可能命中系统缓存。若实际为 full，表示使用了整图读取。')
    for mode, records in results.items():
        times = [r['seconds'] for r in records]
        first = [r['seconds'] for r in records if r['first']]
        first_ms = f'{median(first)*1e3:.1f}' if first else '-'
        actual = dict(Counter(r['mode'] for r in records))
        print(f'{mode:5} n={len(times)} actual={actual} total={sum(times):.3f} s '
              f'p50={median(times)*1e3:.1f} ms first_p50={first_ms} ms (n={len(first)})')
    return results


if __name__ == '__main__':
    benchmark(SETTINGS)
