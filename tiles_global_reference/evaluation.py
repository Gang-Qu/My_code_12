"""Full-frame validation, real reconstruction and paired reference ablations."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data import train_depth_threshold
from evaluate import endpoint_errors, endpoint_report
from metrics import DEPTH_BIN_WIDTH_M, EpochStats, RELATIVE_ERROR_LIMIT, STATS_STRIP_PIXELS
from outputs import save_result, write_depth_report
from tile_inference import tile_plan
from .frames import read_frame
from .network import predict


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def _csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _real_stats(z, mask):
    # Percentiles within each measured ROI, never interpreted as agreement with GT.
    sample = z[mask]
    p05, p50, p95 = np.percentile(sample, [5, 50, 95], overwrite_input=True)
    below = int(np.count_nonzero(sample < 5.))
    return dict(valid_pixels=sample.size, below_5m_pixels=below, below_5m_fraction=below/sample.size,
                p05_m=float(p05), p50_m=float(p50), p95_m=float(p95))


class _Report:
    def __init__(self, folder, c, split, save, enabled):
        self.folder, self.c, self.split = folder, c, split
        self.real, self.enabled = split == 'real', enabled
        self.save = save and split != 'train'
        self.rows, self.reports = [], []
        self.endpoints = np.zeros((2,2),np.float64)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.joint = None
        if c['pipeline'] == 'joint' and c.get('joint_controls', False) and split != 'train':
            from tiles_region_joint.evaluation import Evaluation
            self.joint = Evaluation(folder/'joint_controls', c, split)
        elif not self.real:
            self.stats = EpochStats(c)

    def add(self, net, device, frame, mask):
        c = self.c
        z, report, extras = predict(net, frame, c, device, controls=self.joint is not None, enabled=self.enabled)
        name = frame['name']
        if z.shape != mask.shape or not np.isfinite(z).all():
            raise ValueError(f'{name}: expected finite depth of shape {mask.shape}, got {z.shape}')
        row = dict(source=name, pixels=z.size, invalid_fraction=1.-float(frame['measurement_valid'].mean()))
        if not self.real:
            row['depth_in_range_percent'] = float(frame['coverage_percent'])
        if self.joint is not None:
            # Reuse the evaluator's E accumulator instead of scoring this 20 MP image twice.
            maps, edge, plan = extras
            row.update(self.joint.add(frame, maps, plan, edge, save=self.save)['E'])
        elif not self.real:
            row.update(self.stats.update(z[None], frame['gt'][None], mask[None]))
        if self.real:
            row.update(_real_stats(z, mask))
        if 'endpoint_tags' in frame:
            sums = endpoint_errors(z,frame['endpoint_tags'],c)
            self.endpoints += sums
            for key,values in endpoint_report(sums,c).items():
                row[key+'_pixels'] = values['pixels']
                row[key+'_mae_to_endpoint_m'] = values['mae_to_endpoint_m']
        if report is not None:
            self.reports.append(dict(file=name, **report))
            # Agreement between windows before blending, not an accuracy against GT.
            row.update(report.get('all', {}).get('corrected', {}))
        if self.save:
            meta = dict(sensor_origin_yx=list(map(int, frame['origin_yx'])),
                        sensor_hw=list(map(int, frame['sensor_hw'])), hw=list(z.shape),
                        coordinate_origin='Sensor top left, zero-based y,x. Tile starts relative to ROI.',
                        tile_plan=tile_plan(z.shape, c), use_references=self.enabled)
            key = 'real_save_npz' if self.real else 'test_save_npz'
            save_result(self.folder, f'{len(self.rows):04d}_{name}', frame['y'], z, meta, c,
                        None if self.real else frame['gt'], measurement_valid=frame['measurement_valid'],
                        save_npz=c.get(key, True))
        self.rows.append(row)
        return z

    def finish(self, epoch, skipped):
        if self.joint is not None:
            result = self.joint.finish()['E']
        else:
            result = {} if self.real else self.stats.result()
        if self.real:
            n = sum(r['valid_pixels'] for r in self.rows)
            below = sum(r['below_5m_pixels'] for r in self.rows)
            result.update(valid_pixels=n, invalid_fraction=1.-n/sum(r['pixels'] for r in self.rows),
                          below_5m_pixels=below, below_5m_fraction=below/n,
                          median_of_frame_quantiles={k: float(np.median([r[k] for r in self.rows]))
                                                     for k in ('p05_m','p50_m','p95_m')})
        result.update(epoch=epoch, per_image=self.rows, skipped_frames=skipped,
                      evaluation=dict(split=self.split, use_references=self.enabled, retained_frames=len(self.rows),
                                      total_frames=len(self.rows)+len(skipped)))
        if not self.real:
            result['evaluation'].update(bin_width_m=float(DEPTH_BIN_WIDTH_M), relative_error_limit=RELATIVE_ERROR_LIMIT,
                                        min_depth_in_range_percent=train_depth_threshold(self.c))
        if self.split == 'sim' and self.c.get('report_test_endpoints',False):
            result['out_of_range'] = endpoint_report(self.endpoints,self.c)
        if self.split == 'sim' and self.c.get('plots', True):
            write_depth_report(self.folder, result)
        else:
            _json(self.folder/'metrics.json', result)
            if not self.real:
                _csv(self.folder/'depth_bins.csv', result['depth_bins'])
        _csv(self.folder/'per_frame.csv', [{k: v for k, v in r.items() if k != 'detail'} for r in self.rows])
        if self.reports:
            _json(self.folder/'tile_consistency.json', dict(per_image=self.reports))
        return result


def _compare(main, baseline, with_ref, without_ref, mask):
    # Use float64 strips rather than allocating another full-size difference map.
    step = max(1, STATS_STRIP_PIXELS // mask.shape[1])
    total = 0.
    for r in range(0, len(mask), step):
        rows = slice(r,r+step)
        delta = np.subtract(with_ref[rows], without_ref[rows], dtype=np.float64)
        total += np.abs(delta).sum(where=mask[rows])
    row, control = main.rows[-1], baseline.rows[-1]
    change = float(total / row['valid_pixels'])
    row['mean_abs_change_m'] = change
    data = dict(source=row['source'], valid_pixels=row['valid_pixels'], mean_abs_change_m=change)
    for k in (('p50_m','below_5m_fraction') if main.real else ('mae_m','bias_m','accuracy_3pct')):
        data['with_'+k], data['without_'+k] = row[k], control[k]
    for k in ('overlap_mae_m', 'mean_abs_pair_bias_m'):
        data['with_'+k], data['without_'+k] = row.get(k), control.get(k)
    if not main.real:
        data['mae_improvement_m'] = control['mae_m'] - row['mae_m']
    return data


@torch.no_grad()
def evaluate(net, c, device, pairs, split, folder, save, *, epoch=0, max_frames=None):
    """Score the same native pixels with and optionally without the reference branch."""
    if split not in ('sim','real','train'):
        raise ValueError(f'Unknown split={split!r}')
    if max_frames is not None and (split != 'train' or type(max_frames) is not int or max_frames < 1):
        raise ValueError('max_frames is only for optional training-set evaluation and must be positive')
    folder = Path(folder)
    net.eval()
    main = _Report(folder, c, split, save, c['use_references'])
    baseline = None
    if main.enabled and c.get('compare_without_references', False):
        baseline = _Report(folder/'without_references', c, split, save, False)
    skipped, changes = [], []
    for index, pair in enumerate(pairs, 1):
        frame = read_frame(c, split, pair)
        mask = np.asarray(frame['measurement_valid'], dtype=bool)
        if split != 'real':
            gt = frame['gt']
            mask = (mask & np.asarray(frame['valid'], dtype=bool) & np.isfinite(gt)
                    & (gt >= c['depth_min']) & (gt <= c['depth_max']))
            del gt
            if frame['coverage_percent'] < train_depth_threshold(c) or not mask.any():
                skipped.append(frame['name'])
                del frame, mask
                continue
        elif not mask.any():
            raise ValueError(f"{frame['name']}: real ROI has no valid measurement pixels")
        rows,cols = tile_plan(mask.shape,c)['grid_hw']
        print(f"[{split} {index}/{len(pairs)}] {frame['name']} {mask.shape} "
              f"reconstruction={rows}x{cols} ({rows*cols} windows)", flush=True)
        z = main.add(net, device, frame, mask)
        if baseline is not None:
            off = baseline.add(net, device, frame, mask)
            changes.append(_compare(main, baseline, z, off, mask))
            del off
        del z, frame, mask
        if max_frames is not None and len(main.rows) >= max_frames:
            break
    if not main.rows:
        if split == 'train':
            print('[train metrics] No eligible frames for in-range evaluation. Continuing training.')
            result = dict(epoch=epoch, skipped_frames=skipped, valid_pixels=0, per_image=[])
            _json(folder/'metrics.json',result)
            return result
        raise ValueError(f'{split}: no eligible frames. Check min_train_depth_percent, depth range and ROI.')
    if baseline is not None:
        baseline.finish(epoch, skipped)
        _csv(folder/'reference_comparison.csv', changes)
    return main.finish(epoch, skipped)
