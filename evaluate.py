"""Evaluate reconstructed full frames, with one vote per supervised sensor pixel."""
from time import perf_counter
import numpy as np
from pathlib import Path

from data import configured_extensions, keep_training_frame, paired_files, read_pair, train_depth_threshold
from metrics import EpochStats
from outputs import write_depth_report, save_result
from reconstruct_real import inference_model, inference_options, geometry, reconstruct
from settings import SETTINGS, tiled, validate_spatial
from prep_preview import previews
from sampling import gather


def evaluate(net, c, pairs, folder, device, epoch, skipped_frames=(), export_images=True, *, split='test'):
    train = split == 'train'
    def frames():
        for image, label in pairs:
            if not train and c.get('report_test_endpoints', False):
                endpoints = {}
                frame = read_pair(image, label, c, endpoint_masks=endpoints)
                frame[3]['_endpoints'] = endpoints.pop('tags')
            else:
                frame = read_pair(image, label, c, training=train)
            yield image, label, frame
    return evaluate_frames(net, c, frames(), folder, device, epoch, skipped_frames=skipped_frames,
                           export_images=export_images and not train, split=split,
                           progress_total=len(pairs) if train else None)


def endpoint_errors(pred, tags, c):
    """Accumulate distances to the simulated endpoints, never to unknown out-of-range depths."""
    sums = np.zeros((2, 2), np.float64)
    for row, tag, z in ((0, -1, c['depth_min']), (1, 1, c['depth_max'])):
        v = pred[tags == tag]
        sums[row] = v.size, np.abs(v - np.float32(z)).sum(dtype=np.float64)
    return sums


def endpoint_report(sums, c):
    result = {}
    for name, (n, total), z in zip(('below', 'above'), sums, (c['depth_min'], c['depth_max'])):
        result[name] = dict(pixels=int(n), endpoint_m=z, mae_to_endpoint_m=float(total/n) if n else None)
    return result


def evaluate_frames(net, c, frames, folder, device, epoch, *, skipped_frames=(),
                    export_images=False, split='test', train_population=None, progress_total=None):
    """Stream one whole frame at a time. Both splits use the frozen epoch-end model."""
    validate_spatial(c)
    if type(c.get('test_save_npz', True)) is not bool:
        raise ValueError('test_save_npz must be True or False')
    threshold = train_depth_threshold(c)
    net.eval()
    stats = EpochStats(c)
    endpoints = None
    rows = []
    skipped = list(skipped_frames)
    folder.mkdir(parents=True, exist_ok=True)
    begin = start = perf_counter()
    if progress_total:
        print(f"\n[train eval] epoch={epoch} full frames=0/{progress_total}", flush=True)

    def progress(n):
        if progress_total and (n == 1 or n % 10 == 0 or n == progress_total):
            eta = (perf_counter()-begin) * (progress_total-n) / n
            print(f"[train eval] epoch={epoch} full frames={n}/{progress_total} ETA={eta:.0f}s",
                  end='\n' if n == progress_total else '\r', flush=True)

    for i, (image, label, (y, gt, valid, meta)) in enumerate(frames):
        tags = meta.pop('_endpoints', None)
        if train_population is None and not keep_training_frame(meta, threshold):
            skipped.append(str(label))
            progress(i+1)
            start = perf_counter()
            continue
        ready = perf_counter()
        show_mask = not tiled(c) and export_images and not rows and c.get('save_sampling_preview', False)
        if tiled(c):
            pred = reconstruct(net, y, c, device, meta=meta)
        elif c.get('phase_arch') == 'fusion':
            output = reconstruct(net, y, c, device, return_coords=show_mask, meta=meta)
            if show_mask:
                pred, coords = output
            else:
                pred = output
            del output
        elif show_mask:
            pred, coords = reconstruct(net, y, c, device, return_coords=True)
        else:
            pred = reconstruct(net, y, c, device)
        inferred = perf_counter()
        rows.append(dict(source=image.name, **stats.update(pred[None], gt[None], valid[None])))
        if tags is not None:
            if endpoints is None:
                endpoints = np.zeros((2, 2), np.float64)
            sums = endpoint_errors(pred, tags, c)
            endpoints += sums
            rows[-1]['out_of_range'] = endpoint_report(sums, c)
            del tags
        if 'tile_consistency' in meta:
            rows[-1]['tile_consistency'] = meta['tile_consistency']
        if 'pixel_counts' in meta:
            rows[-1]['pixel_counts'] = meta['pixel_counts']
        scored = perf_counter()
        if show_mask:
            folder.mkdir(parents=True, exist_ok=True)
            sample_dir = folder / f'sampling_{coords.shape[0]}_parts'
            previews(sample_dir, i, y, gt, valid, *(gather(a, coords) for a in (y, gt, valid)), c)
            np.save(sample_dir / 'coords_yx.npy', coords)
        if export_images:
            save_result(folder, f'{i:04d}_{image.stem}', y, pred, geometry(y, c, meta), c, gt,
                        save_npz=c.get('test_save_npz', True))
        if c.get('profile_reconstruction'):
            times = dict(read_crop=ready-start, reconstruct=inferred-ready,
                         metrics=scored-inferred, export=perf_counter()-scored)
            rows[-1]['timing_s'] = times
            print(f'{image.name} {y.shape}: ' + ' '.join(f'{k}={v:.3f}s' for k, v in times.items()), flush=True)
        del y, gt, valid, pred
        progress(i+1)
        start = perf_counter()
    result = dict(**stats.result(), epoch=epoch, per_image=rows, skipped_frames=skipped,
                  evaluation=dict(split=split,
                                  min_depth_in_range_percent=threshold, retained_frames=len(rows),
                                  total_frames=len(rows) + len(skipped), bin_width_m=.1, relative_error_limit=.03,
                                  rule='abs(pred-gt)/gt <= 0.03', config=c))
    if endpoints is not None:
        result['out_of_range'] = endpoint_report(endpoints, c)
    if train_population is not None:
        result['evaluation'].update(eligible_train_frames=train_population,
                                    fixed_subset=len(rows) < train_population)
    write_depth_report(folder, result)
    return result


def standalone(settings):
    split = settings.get('standalone_eval_split', 'test')
    if split not in ('train', 'test'):
        raise ValueError("standalone_eval_split must be 'train' or 'test'")
    training = split == 'train'
    folder = Path(settings['output']) / ('evaluation_train' if training else 'evaluation')
    net, config, label = inference_model(settings, folder / 'weight_load.json')
    config.update(strict_inference_weights=settings['strict_inference_weights'],
                  report_test_endpoints=settings.get('report_test_endpoints', True),
                  min_train_depth_percent=train_depth_threshold(settings),
                  test_save_npz=settings.get('test_save_npz', True), standalone_eval_split=split,
                  **inference_options(settings))
    prefix = 'train' if training else 'val'
    for key in (prefix + '_image_extensions', 'depth_extensions'):
        config[key] = sorted(configured_extensions(settings, key))
    config.update({prefix+key: settings[prefix+key] for key in ('_y', '_depth')})
    pairs = paired_files(settings[prefix+'_y'], settings[prefix+'_depth'], training=training, config=config)
    return evaluate(net, config, pairs, folder, settings['device'], label, split=split)


if __name__ == '__main__':
    standalone(SETTINGS)
