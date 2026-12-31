"""Same-weight comparisons on the original detector lattice, after inverse interleaving."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from data import train_depth_threshold
from evaluate import endpoint_errors, endpoint_report
from metrics import DEPTH_BIN_WIDTH_M, EpochStats, STATS_STRIP_PIXELS
from outputs import save_result, write_depth_report
from phase_guided_tiles.panels import DEPTH, _header, _render, _text
from tiles_global_reference.evaluation import _csv, _json, _real_stats
from tiles_global_reference.frames import read_frame
from .geometry import BlockPhase
from .reconstruction import predict_stages


def _pair_sums(z, valid, gt, block_hw, flat_m):
    """Rows: across physical blocks, within blocks. Count each valid edge exactly once."""
    sums = np.zeros((2, 6), dtype=np.float64)
    for axis, pitch in enumerate(block_hw):
        v = np.moveaxis(valid, axis, -1)
        p = np.moveaxis(z, axis, -1)
        g = None if gt is None else np.moveaxis(gt, axis, -1)
        seam = np.arange(1, v.shape[1]) % pitch == 0
        step = max(1, STATS_STRIP_PIXELS // v.shape[1])
        for i in range(0, len(v), step):
            strip = slice(i, i+step)
            ok = v[strip, 1:] & v[strip, :-1]
            dz = np.subtract(p[strip, 1:], p[strip, :-1], dtype=np.float64)
            if g is not None:
                dg = np.subtract(g[strip, 1:], g[strip, :-1], dtype=np.float64)
                error = np.abs(dz - dg)
                flat = np.abs(dg) <= flat_m
            np.abs(dz, out=dz)
            for row, position in zip(sums, (seam, ~seam)):
                use = ok & position
                row[:2] += (np.count_nonzero(use), dz.sum(where=use))
                if g is not None:
                    row[2] += error.sum(where=use)
                    use &= flat
                    row[3:] += (np.count_nonzero(use), dz.sum(where=use), error.sum(where=use))
    return sums


def _scores(sums, real):
    result = {}
    for name, (n, jump, err, nf, jf, ef) in zip(('seam', 'interior'), sums):
        result[name+'_pairs'] = int(n)
        result[name+'_jump_m'] = float(jump/n) if n else None
        if not real:
            result[name+'_gradient_mae_m'] = float(err/n) if n else None
            result[name+'_flat_pairs'] = int(nf)
            result[name+'_flat_jump_m'] = float(jf/nf) if nf else None
            result[name+'_flat_gradient_mae_m'] = float(ef/nf) if nf else None
    a, b = result['seam_jump_m'], result['interior_jump_m']
    result['seam_excess_m'] = a-b if a is not None and b is not None else None
    return result


def _comparison(path, maps, gt, mask, c):
    # Only this overview is resized. Both depth TIFFs and every metric use native pixels.
    h, w = mask.shape
    scale = c.get('preview_width', 640) / max(w, h/1.5)
    size = max(1, round(w*scale)), max(1, round(h*scale))
    cell = max(size[0], 380)
    panels = [('Stage 1', maps[1]), ('Stage 2', maps[2])]
    if gt is not None:
        panels.append(('Ground truth', gt))
    limits = (c['depth_min'], c['depth_max'])
    with Image.new('RGB', (len(panels)*(cell+16)+16, size[1]+122), '#f6f8fb') as canvas:
        draw = ImageDraw.Draw(canvas)
        note = f'{w} x {h} px    /    ' + ('Simulation' if gt is not None else 'Real measurement, no GT')
        _header(draw, canvas, 'Block phase DA', note, limits, False, 16)
        for i, (title, values) in enumerate(panels):
            x = 16+i*(cell+16)
            _text(draw, x, 87, title, cell, 16, bold=True)
            canvas.paste(_render(values, size, limits, DEPTH, mask), (x+(cell-size[0])//2, 105))
        canvas.save(path, compress_level=2)


@torch.no_grad()
def evaluate(net, c, device, pairs, split, folder, save, *, epoch=0):
    """Use a common mask and checkpoint. Return the primary stage's pooled metrics."""
    if split not in ('sim', 'real', 'train'):
        raise ValueError(f'Unexpected split={split!r}')
    real, main = split == 'real', c['stage']
    stages = [1, 2] if split != 'train' and c.get('compare_stages', False) else [main]
    flat_m = c.get('seam_flat_m', .02)
    if not 0 <= flat_m < np.inf:
        raise ValueError('seam_flat_m must be finite and nonnegative')
    folder = Path(folder)
    paths = {s: folder if s == main else folder/f'stage{s}' for s in stages}
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    stats = {} if real else {s: EpochStats(c) for s in stages}
    totals = {s: np.zeros((2, 6)) for s in stages}
    endpoints = {s: np.zeros((2, 2)) for s in stages}
    rows, skipped = {s: [] for s in stages}, []
    net.eval()
    for i, pair in enumerate(pairs, 1):
        frame = read_frame(c, split, pair)
        name, gt = frame['name'], frame['gt']
        mask = np.asarray(frame['measurement_valid'], dtype=bool)
        if not real:
            mask = mask & frame['valid'] & np.isfinite(gt) & (gt >= c['depth_min']) & (gt <= c['depth_max'])
            if frame['coverage_percent'] < train_depth_threshold(c) or not mask.any():
                skipped.append(name)
                continue
        elif not mask.any():
            raise ValueError(f'{name}: real ROI has no valid measurement pixels')
        label = f'{len(rows[main]):04d}_{name}'
        geometry = BlockPhase(mask.shape, c['block_hw'], c['grid_xy'],
                              grouped=c.get('grouped_sampling', False)).summary()
        print(f'[{split} {i}/{len(pairs)}] {name} {mask.shape} stages={stages}', flush=True)
        maps = predict_stages(net, frame, c, device, stages)
        for s in stages:
            z = maps[s]
            if z.shape != mask.shape or not np.isfinite(z).all():
                raise ValueError(f'{name} stage {s}: expected finite depth of shape {mask.shape}, got {z.shape}')
            row = dict(source=name, stage=s)
            if real:
                row.update(_real_stats(z, mask))
            else:
                row.update(stats[s].update(z[None], gt[None], mask[None]))
                if 'endpoint_tags' in frame:
                    endpoints[s] += endpoint_errors(z, frame['endpoint_tags'], c)
            sums = _pair_sums(z, mask, gt, geometry['block_hw'], flat_m)
            totals[s] += sums
            row.update(_scores(sums, real))
            rows[s].append(row)
            if save:
                meta = dict(tile_plan=None, stage=s, block_phase=geometry, hw=list(mask.shape),
                            sensor_origin_yx=list(map(int, frame['origin_yx'])),
                            sensor_hw=list(map(int, frame['sensor_hw'])))
                save_result(paths[s], label, frame['y'], z, meta, c, gt,
                            measurement_valid=frame['measurement_valid'],
                            save_npz=split != 'train' and c.get('real_save_npz' if real else 'test_save_npz', True))
        if save and len(stages) == 2:
            _comparison(folder/(label+'_stages.png'), maps, gt, mask, c)
        del maps, z, frame, gt, mask

    if not rows[main] and split != 'train':
        raise ValueError(f'{split}: no eligible frames. Check min_train_depth_percent, depth range and ROI.')
    results = {}
    for s, directory in paths.items():
        if real:
            n = sum(r['valid_pixels'] for r in rows[s])
            below = sum(r['below_5m_pixels'] for r in rows[s])
            result = dict(valid_pixels=n, below_5m_pixels=below, below_5m_fraction=below/n)
        else:
            result = stats[s].result()
            if split == 'sim' and c.get('report_test_endpoints', False):
                result['out_of_range'] = endpoint_report(endpoints[s], c)
        result.update(_scores(totals[s], real))
        result.update(epoch=epoch, stage=s, per_image=rows[s], skipped_frames=skipped,
                      evaluation=dict(split=split, block_hw=c['block_hw'], grid_xy=c['grid_xy'],
                                      grouped_sampling=c.get('grouped_sampling', False),
                                      decode_hw=c.get('decode_hw'), decode_overlap_hw=c.get('decode_overlap_hw'),
                                      full_decode=True,
                                      seam_flat_m=flat_m, bin_width_m=float(DEPTH_BIN_WIDTH_M),
                                      retained_frames=len(rows[s]), total_frames=len(pairs)))
        if split == 'sim' and c.get('plots', True):
            write_depth_report(directory, result)
        else:
            _json(directory/'metrics.json', result)
            if not real:
                _csv(directory/'depth_bins.csv', result['depth_bins'])
        if rows[s]:
            _csv(directory/'per_frame.csv', [{k: v for k, v in r.items() if k != 'detail'} for r in rows[s]])
        results[s] = result
    if len(stages) == 2:
        fields = [k for k in rows[main][0] if k != 'detail' and k in results[main]]
        comparison = [r for pair in zip(rows[1], rows[2]) for r in pair] + [results[1], results[2]]
        _csv(folder/'stage_comparison.csv', [dict(source=r.get('source', 'pooled'),
                                                 **{k: r[k] for k in fields}) for r in comparison])
    return results[main]
