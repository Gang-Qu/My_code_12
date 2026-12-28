"""Paired, pixel-pooled simulation scores and GT-free real-image seam diagnostics."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from metrics import EpochStats, STATS_STRIP_PIXELS


METHODS = tuple("ABCDE")


def _bands(starts, width, length, radius):
    """Edge e joins pixels e-1 and e. Centre each strip on the true overlap midline."""
    if not starts or starts[0] != 0 or starts[-1] + width != length:
        raise ValueError("Tile plan and reconstructed image do not cover the same ROI")
    centres = [(a + width + b) // 2 for a, b in zip(starts, starts[1:])]
    for i, centre in enumerate(centres):
        # Assign each edge to at most one transition. Final overlaps can be wider.
        left = (centres[i-1] + centre)//2 + 1 if i else 1
        right = (centre + centres[i+1])//2 if i+1 < len(centres) else length - 1
        room = min(centre-left, right-centre)
        if room < 1:
            continue
        r = min(radius, (room-1)//3)
        overlap = starts[i] + width - starts[i+1]
        # Choose comparison strips outside the blend where possible. All three
        # strips are disjoint, equal width and share the same normal direction.
        offset = min(room-r, max(2*r+1, (overlap+1)//2 + r + 1))
        yield centre-r, centre+r+1, offset


def _steps(strip, x0, x1):
    return np.subtract(strip[:, x0:x1], strip[:, x0-1:x1-1], dtype=np.float64)


def _seams(predictions, ok, gt, plan, radius, flat_m):
    """Accumulate count, central |step| and average flanking |step| on matched triples."""
    out = np.zeros((len(METHODS), 3), dtype=np.float64)
    for axis, key in enumerate(('starts_y', 'starts_x')):
        mask = np.moveaxis(ok, axis, -1)
        truth = np.moveaxis(gt, axis, -1) if gt is not None else None
        maps = [np.moveaxis(predictions[k], axis, -1) for k in METHODS]
        for lo, hi, gap in _bands(plan[key], plan['tile_hw'][axis], mask.shape[1], radius):
            strips = [(lo+d, hi+d) for d in (0, -gap, gap)]
            rows = max(1, STATS_STRIP_PIXELS//(hi-lo))
            for i in range(0, len(mask), rows):
                sub = slice(i, i+rows)
                valid = mask[sub]
                use = np.ones((len(valid), hi-lo), dtype=bool)
                for a, b in strips:
                    use &= valid[:, a:b] & valid[:, a-1:b-1]
                    if truth is not None:
                        use &= np.abs(_steps(truth[sub], a, b)) <= flat_m
                count = int(use.sum())
                if count:
                    for dest, plane in zip(out, maps):
                        core, left, right = (np.abs(_steps(plane[sub], a, b)).sum(where=use)
                                             for a, b in strips)
                        dest += (count, core, (left+right)/2)
    return out


def _scores(totals):
    n, core, nearby = totals
    return dict(seam_pairs=int(n), seam_jump_m=float(core/n) if n else None,
                nearby_jump_m=float(nearby/n) if n else None,
                seam_excess_m=float((core-nearby)/n) if n else None)


def _flat(row):
    fields = {k:v for k,v in row.items() if k not in ('detail', 'depth_bins')}
    fields.update(row.get('detail', {}))
    return fields


def _csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_bins(path, pooled):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 8), constrained_layout=True)
    axes = fig.subplots(3, 1, sharex=True)
    for k, color in zip(METHODS, ('#586471','#d17713','#7c50b8','#098e82','#bb3141')):
        bins = pooled[k]['depth_bins']
        x = [(b['lower_m']+b['upper_m'])/2 for b in bins]
        for ax, key, scale, label in zip(axes, ('mae_m', 'delta1', 'accuracy_3pct'),
                                         (1, 100, 100), ('MAE (m)', 'Delta 1 (%)', 'Within 3% (%)')):
            y = [np.nan if b[key] is None else b[key]*scale for b in bins]
            ax.plot(x, y, '.-', color=color, label=k, linewidth=1.3)
            ax.set_ylabel(label)
            ax.grid(alpha=.22)
    axes[0].legend(loc='best', ncol=5)
    axes[-1].set_xlabel('Ground-truth depth (m), 0.1 m bins')
    fig.suptitle('Simulation | pooled valid pixels | empty bins omitted')
    fig.savefig(path, dpi=150)


class Reporter:
    """Use one common mask per frame. Never derive GT-based scores for real inputs."""

    def __init__(self, folder, c, split):
        if split not in ('sim', 'real'):
            raise ValueError("split must be 'sim' or 'real'")
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.radius = c.get('seam_band_px', 12)
        self.flat = c.get('seam_flat_m', .02)
        if type(self.radius) is not int or self.radius < 0:
            raise ValueError('seam_band_px must be a nonnegative integer')
        if not 0 <= self.flat < np.inf:
            raise ValueError('seam_flat_m must be finite and nonnegative')
        self.plots = c.get('plots', True)
        self.sim = split == 'sim'
        self.c = c
        self.stats = {k:EpochStats(c) for k in METHODS} if self.sim else {}
        self.sums = np.zeros((len(METHODS), 3), dtype=np.float64)
        self.frames = []

    def add(self, frame, predictions, plan):
        if set(predictions) != set(METHODS):
            raise ValueError('Expected predictions A, B, C, D and E')
        mask = np.asarray(frame['measurement_valid'], dtype=bool)
        if mask.ndim != 2:
            raise ValueError('Expected a 2D measurement validity mask')
        for k, p in predictions.items():
            if p.shape != mask.shape or not np.isfinite(p).all():
                raise ValueError(f"{frame['name']} {k}: prediction must be finite, shape {mask.shape}")
        gt = None
        if self.sim:
            gt, valid = frame['gt'], frame['valid']
            if gt is None or valid is None or gt.shape != mask.shape or valid.shape != mask.shape:
                raise ValueError(f"{frame['name']}: simulation requires aligned metric GT and validity")
            mask = (mask & valid.astype(bool, copy=False) & np.isfinite(gt)
                    & (gt >= self.c['depth_min']) & (gt <= self.c['depth_max']))
        totals = _seams(predictions, mask, gt, plan, self.radius, self.flat)
        self.sums += totals
        result = {}
        for k, values in zip(METHODS, totals):
            stats = _scores(values)
            if self.sim:
                stats.update(self.stats[k].update(predictions[k][None], gt[None], mask[None]))
            result[k] = stats
            self.frames.append(dict(frame=str(frame['name']), method=k, **stats))
        return result

    def finish(self):
        if not self.frames:
            raise ValueError('No frames evaluated')
        pooled = {}
        for key, sums in zip(METHODS, self.sums):
            entry = dict(frames=len(self.frames)//len(METHODS), **_scores(sums))
            if self.sim:
                entry.update(self.stats[key].result())
            pooled[key] = entry
        for name, data in [('summary', pooled), ('per_frame', self.frames)]:
            (self.folder/f'{name}.json').write_text(
                json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
        _csv(self.folder/'summary.csv', [dict(method=k, **_flat(s)) for k,s in pooled.items()])
        _csv(self.folder/'per_frame.csv', [_flat(s) for s in self.frames])
        if self.sim:
            _csv(self.folder/'depth_bins.csv', [dict(method=k, **b)
                for k,s in pooled.items() for b in s['depth_bins']])
            if self.plots and pooled['A']['valid_pixels']:
                _plot_bins(self.folder/'depth_bins.png', pooled)
        return pooled
