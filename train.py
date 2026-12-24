"""Depth training on independent native tile batches or full interleaved partitions."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import hashlib
from time import perf_counter
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from data import TIFF_EXT, configured_extensions, paired_files, read_pair, keep_training_frame, train_depth_threshold
from evaluate import evaluate, evaluate_frames
from global_depth import coarse_loss, fuse_depth, training_overview
from lr_schedule import make_scheduler, update_scheduler
from depth_audit import audit_pair, write_audit
from metrics import loss_terms, make_amp
from model import DepthModel
from outputs import save_result
from prepare_dataset import digest, signature
from reconstruct_real import reconstruct, run_real, sampling_rule
from sampling import LEGACY_RULE, RULE, REGULAR_RULE, phase_plan, restore
from settings import SETTINGS, tiled, validate_spatial
from tile_input import mapped_training_frame, is_mapped_frame, tile_read_stats
from tile_training import training_windows, overlap_loss
from train_filter import filter_entry, load_train_filter, save_train_filter


def optimizer_for(net, c):
    groups = []
    encoder, decoder = net.encoder_decoder()
    lite = getattr(net, 'backend', None) in ('psf_lite', 'psf_corr', 'psf_dpt')
    if lite:
        key = f'lr_{net.backend}'
        rate = c.get(key, 3e-4)
        if not isinstance(rate, (float, int)) or isinstance(rate, bool) or not np.isfinite(rate) or rate <= 0:
            raise ValueError(f'{key} must be positive and finite')
    for module, lr in ((encoder, c['lr_encoder']), (decoder, c['lr_decoder']),
                       (net.coord_embed, c['lr_extra']), (net.refiner, c['lr_extra'])):
        if module is not None:
            params = [p for p in module.parameters() if p.requires_grad]
            if params:
                groups.append(dict(params=params, lr=rate if lite else lr))
    if net.calibration is not None:
        groups.append(dict(params=net.calibration.parameters(), lr=c['lr_calibration'], weight_decay=0.))
    if getattr(net, 'phase_fusion', None) is not None:
        groups.append(dict(params=net.phase_fusion.parameters(), lr=c.get('lr_phase_fusion', 1e-3)))
    if net.mask is not None:
        params = [p for p in net.mask.parameters() if p.requires_grad]
        if params:
            groups.append(dict(params=params, lr=c['lr_mask'], weight_decay=0.))
    if not groups:
        raise ValueError(f'All weights frozen: unfreeze {net.backend} or enable a trainable optional module')
    return torch.optim.AdamW(groups)


def training_records(c):
    source = c.get('training_input', 'prepared')
    if source == 'raw':
        return [dict(image=image, depth=depth)
                for image, depth in paired_files(c['train_y'], c['train_depth'], training=True, config=c)], []
    if source != 'prepared':
        raise ValueError("training_input must be 'raw' or 'prepared'")
    prep = Path(c['prepared_dir'])
    manifest = json.loads((prep / 'manifest.json').read_text())
    saved = dict(manifest['preprocessing'])
    if manifest['rule'] == LEGACY_RULE:
        saved.update(phase_grid_xy=[4, 2], center_crop_hw=None)
    allowed_rules = (REGULAR_RULE,) if c['phase_mask_mode'] == 'regular' else (LEGACY_RULE, RULE)
    if manifest['rule'] not in allowed_rules or saved != signature(c):
        raise ValueError('Sampling or preprocessing changed. Run prepare_dataset.py again.')
    extensions = configured_extensions(c, 'train_image_extensions')
    depth_extensions = configured_extensions(c, 'depth_extensions')
    rows = []
    for row in manifest['train']:
        if Path(row.get('source', '')).suffix.lower() not in extensions:
            continue
        depth_path = row.get('depth_source') or row.get('depth_audit', {}).get('source')
        if depth_path:
            if Path(depth_path).suffix.lower() not in depth_extensions:
                continue
        elif not TIFF_EXT <= depth_extensions:
            raise ValueError('旧缓存未记录标签后缀；请按当前 depth_extensions 重新预处理或使用 raw 模式。')
        rows.append(row)
    formats = manifest.get('input_formats')
    if formats and Path(c['train_y']).is_dir() and Path(c['train_depth']).is_dir():
        previous_images = set(formats['train_image_extensions'])
        previous_depths = set(formats['depth_extensions'])
        if extensions - previous_images or depth_extensions - previous_depths:
            for image, depth in paired_files(c['train_y'], c['train_depth'], training=True, config=c):
                if image.suffix.lower() not in previous_images or depth.suffix.lower() not in previous_depths:
                    raise ValueError(f'当前设置选中了未缓存的格式：{image.name}, {depth.name}；请重新预处理或使用 raw 模式。')
    if manifest['train'] and not rows:
        raise ValueError(f'缓存中没有匹配的测量图 {sorted(extensions)} 和标签 {sorted(depth_extensions)}；请重新预处理或使用 raw 模式。')
    skipped = []
    legacy_stems = None
    for info in manifest.get('skipped_train', []):
        if Path(info['source']).suffix.lower() not in depth_extensions:
            continue
        if 'measurement_source' in info:
            if Path(info['measurement_source']).suffix.lower() not in extensions:
                continue
        elif Path(c['train_y']).is_dir():
            # Older skipped rows store only the depth path, whose suffix cannot identify the input.
            if legacy_stems is None:
                legacy_stems = {p.stem for p in Path(c['train_y']).iterdir()
                                if p.suffix.lower() in extensions and p.is_file()}
            if Path(info['source']).stem not in legacy_stems:
                continue
        skipped.append(info)
    if any(keep_training_frame(info, train_depth_threshold(c)) for info in skipped):
        raise ValueError('降低阈值后有先前未缓存的帧重新达标；请运行 python prepare_dataset.py 或使用 raw 模式。')
    return rows, skipped


def cached_frame_info(row, c, valid=None):
    info = dict(row.get('depth_audit', {}))
    info.setdefault('source', row.get('depth_source', row['file']))
    if 'depth_in_range_percent' in row:
        info.update(depth_in_range_percent=row['depth_in_range_percent'],
                    supervised_pixels=row['supervised_pixels'])
    elif 'crop' in info:
        info['depth_in_range_percent'] = 100 * info['crop']['in_range'] / info['crop']['pixels']
    else:
        if valid is None:
            with np.load(Path(c['prepared_dir']) / row['file']) as frame:
                valid = frame['valid']
        count = int(valid.sum())
        h, w = row['hw']
        info.update(supervised_pixels=count, depth_in_range_lower_bound_percent=100 * count / (h*w))
        # Old NPZ zeros can mean either invalid measurement or out-of-range GT.
        if count and not keep_training_frame(info, train_depth_threshold(c)):
            if not all(row.get(k) and Path(row[k]).is_file() for k in ('source', 'depth_source')):
                raise ValueError(f"{row['file']}: 旧缓存缺少深度覆盖率；请用原始配对数据重新预处理。")
            _, _, _, meta = read_pair(row['source'], row['depth_source'], c, training=True)
            info['depth_in_range_percent'] = meta['depth_in_range_percent']
    return info


def audit_training_rows(rows, c, raw):
    if raw:
        return [audit_pair(r['image'], r['depth'], c, training=True) for r in rows]
    return [cached_frame_info(r, c) for r in rows]


def _sample_id(path):
    """Cheap byte-identical candidate filter before SHA256 on large raw frames."""
    size = path.stat().st_size
    sample = hashlib.blake2b(digest_size=16)
    with path.open('rb') as f:
        for offset in (0, size//2, max(0, size-8192)):
            f.seek(offset)
            sample.update(f.read(8192))
    return size, sample.digest()


def check_split_overlap(rows, pairs, c, raw, prefiltered):
    # Identical file contents must have equal lengths. Decode labels only when
    # a byte-for-byte match could involve a frame excluded from supervision.
    # Equal files always have the same samples. Only the full digest decides a match.
    candidates = {image: _sample_id(image) for image, _ in pairs} if raw else {}
    sizes = {key[0] for key in candidates.values()}
    sample_ids = set(candidates.values())
    matches = {}
    candidate_ids = set()
    for row in rows:
        if raw:
            size = row['image'].stat().st_size
            if size not in sizes:
                continue
            identifier = _sample_id(row['image'])
            if identifier not in sample_ids:
                continue
            candidate_ids.add(identifier)
            key = digest(row['image'])
        else:
            key = row['sha256']
        matches.setdefault(key, []).append(row)
    if not matches:
        return
    for image, depth in pairs:
        if raw and candidates[image] not in candidate_ids:
            continue
        group = matches.get(digest(image))
        if not group:
            continue
        if prefiltered:
            raise ValueError('Duplicate measurement across train/test')
        if not keep_training_frame(read_pair(image, depth, c)[3], train_depth_threshold(c)):
            continue
        for row in group:
            if raw:
                info = read_pair(row['image'], row['depth'], c, training=True)[3]
            else:
                info = cached_frame_info(row, c)
            if keep_training_frame(info, train_depth_threshold(c)):
                raise ValueError('Duplicate measurement across train/test')


def load_training_frame(row, c, raw, filter_frame, threshold):
    if raw:
        frame = read_pair(row['image'], row['depth'], c, training=True, for_optimization=True)
        if filter_frame and tiled(c):
            row['_screen'] = filter_entry(frame[3])
        return None if filter_frame and not keep_training_frame(frame[3], threshold) else frame
    with np.load(Path(c['prepared_dir']) / row['file']) as data:
        valid = data['valid']
        if filter_frame and not keep_training_frame(cached_frame_info(row, c, valid), threshold):
            return None
        return data['y'], data['depth'], valid, data['coords_yx']


def training_frames(rows, order, c, raw, filter_frame, threshold):
    """Yield in shuffle order, optionally overlapping one CPU read with training."""
    def load(idx):
        cached = filter_frame and raw and rows[idx].get('_cached_screen', False)
        if cached and not keep_training_frame(rows[idx]['_screen'], threshold):
            return None
        if raw and (not filter_frame or cached) and c.get('tile_mmap', False):
            mapped = mapped_training_frame(rows[idx], c)
            if mapped is not None:
                return mapped
        return load_training_frame(rows[idx], c, raw, filter_frame, threshold)

    if not c.get('train_prefetch', False):
        for idx in order:
            started = perf_counter()
            frame = load(idx)
            yield idx, frame, perf_counter() - started
        return
    with ThreadPoolExecutor(max_workers=1) as worker:
        started = perf_counter()
        pending = worker.submit(load, order[0])
        for i, idx in enumerate(order):
            frame = pending.result()
            if i + 1 < len(order):
                pending = worker.submit(load, order[i + 1])
            yield idx, frame, perf_counter() - started
            started = perf_counter()


def optimization_batches(frames, c, epoch, rows=None):
    """Decode once and transfer only the sampled crops plus an optional small overview."""
    for idx, frame, wait in frames:
        if frame is None or not tiled(c):
            yield idx, frame, wait
            continue
        start = perf_counter()
        y, gt, valid, meta = frame
        oy, ox = meta['sensor_origin_yx']
        h, w = c['tile_hw']
        overview = training_overview(y, gt, valid, c['global_max_side']) if c.get('use_global_depth') else None
        last_bytes = last_calls = 0
        for origins in training_windows(valid, c, epoch, idx):
            regions = [np.s_[r:r+h, x:x+w] for r, x in origins]
            crops = tuple(np.stack([array[region] for region in regions]) for array in (y, gt, valid))
            # Keep a CPU reference only. Never transfer the full frame for backprop.
            info = dict(meta, source_frame=frame, window_origins_yx=[(oy+r, ox+x) for r, x in origins])
            if overview is not None:
                info['overview'] = overview
            if c.get('psf_texture_weight', 0.) > 0:
                from texture_pairs import read_texture_tiles
                info['texture_pair'] = read_texture_tiles(rows[idx], c, *crops, info)
            # Snapshot before prefetch starts the next crop of this same frame.
            io = tile_read_stats(frame)
            if io['mode'] == 'bands':
                size, calls = io['read_bytes'], io['read_calls']
                io.update(read_bytes=size-last_bytes, read_calls=calls-last_calls)
                last_bytes, last_calls = size, calls
            info['tile_io'] = io
            info['tile_prepare_s'] = perf_counter() - start
            yield idx, (*crops, info), wait
            wait = 0.
            start = perf_counter()


def training_batches(rows, order, c, raw, check_frame, threshold, epoch):
    """Prefetch the actual tiles, including mmap page reads, in sampling order."""
    prefetch_tiles = tiled(c) and c.get('train_prefetch', False)
    # Use just one worker. Opening the mapping alone does not read the pixels.
    source = dict(c, train_prefetch=False) if prefetch_tiles else c
    frames = training_frames(rows, order, source, raw, check_frame, threshold)
    batches = optimization_batches(frames, c, epoch, rows)
    if not prefetch_tiles:
        yield from batches
        return
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(next, batches, None)
        while True:
            start = perf_counter()
            item = pending.result()
            wait = perf_counter() - start
            if item is None:
                break
            idx, frame, _ = item
            pending = worker.submit(next, batches, None)
            yield idx, frame, wait


def whole_frame(frame, row, c):
    """Return the uncropped-by-window training input, including legacy prepared samples."""
    if tiled(c):
        source = frame[3].get('source_frame', frame)
        if is_mapped_frame(source):
            return read_pair(row['image'], row['depth'], c, training=True, for_optimization=True)
        return source
    if c.get('training_input', 'prepared') == 'raw':
        return frame
    coords = torch.from_numpy(frame[3])
    arrays = [restore(torch.from_numpy(a), coords, row['hw']).numpy() for a in frame[:3]]
    return (*arrays, dict(hw=row['hw']))


def train_image_name(row):
    return Path(row['image'] if 'image' in row else row.get('source') or row['file'])


def preview_training_frame(net, c, device, folder, epoch, step, row, frame):
    y, gt, valid, meta = whole_frame(frame, row, c)
    was_training = net.training
    try:
        net.eval()
        depth = reconstruct(net, y, c, device, meta=meta)
    finally:
        net.train(was_training)
    source = train_image_name(row)
    name = f'epoch{epoch:03d}_iter{step:06d}_{source.stem}'
    save_result(folder, name, y, depth, meta, c, gt, save_arrays=False)
    summary = dict(epoch=epoch, step=step, source=source.name, preview=name+'.png', hw=list(y.shape),
                   supervised_fraction=float(valid.mean()), pixel_counts=meta.get('pixel_counts'))
    if c.get('training_input') == 'raw':
        summary.update(train_depth_policy=c.get('train_depth_policy', 'ignore'),
                       train_supervised_pixels=int(valid.sum()),
                       train_clipped_pixels=meta.get('train_clipped_pixels', 0))
    if tiled(c):
        summary.update(window_origins_yx=frame[3]['window_origins_yx'],
                       window_supervised_fractions=frame[2].mean(axis=(1, 2)).tolist())
    with (folder/'previews.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, allow_nan=False) + '\n')


def evaluate_training(net, c, rows, folder, device, epoch):
    limit = c.get('train_eval_max_frames')
    indices = list(range(len(rows)))
    if limit is not None and limit < len(rows):
        indices = sorted(np.random.default_rng(c['seed']).choice(len(rows), limit, replace=False).tolist())

    def frames():
        raw = c.get('training_input', 'prepared') == 'raw'
        # Never count a boundary approximation as a measured depth in a report.
        metric_cfg = dict(c, tile_mmap=False, train_depth_policy='ignore')
        for idx, frame, _ in training_frames(rows, indices, metric_cfg, raw, False, train_depth_threshold(c)):
            row = rows[idx]
            yield train_image_name(row), None, whole_frame(frame, row, metric_cfg)

    return evaluate_frames(net, c, frames(), folder, device, epoch, split='train',
                           train_population=len(rows), progress_total=len(indices))


def _synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


@contextmanager
def _timed(seconds, stage, device=None):
    # A preview runs immediately after an asynchronous training update. Charge
    # outstanding optimizer work to training, not the full-frame reconstruction.
    if device is not None:
        _synchronize(device)
    start = perf_counter()
    yield
    seconds[stage] += perf_counter() - start


class TrainingStepTimer:
    def __init__(self, device, read_wait):
        self.device = device
        self.times = dict(read_wait=read_wait)
        _synchronize(device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        self.start = perf_counter()

    def mark(self, stage):
        _synchronize(self.device)
        now = perf_counter()
        self.times[stage] = now - self.start
        self.start = now


def show_progress(epoch, epochs, step, steps, loss, metrics=None, *, scan=None):
    tty = sys.stdout.isatty()
    if not tty and metrics is None:
        return
    width = max(1, shutil.get_terminal_size((100, 24)).columns - 1)
    left = 'screening' if loss is None else (f'loss={loss:.6f}' if metrics is None else f'mean_loss={loss:.6f}')
    if metrics is not None:
        mae, acc = metrics['mae_m'], metrics['accuracy_3pct']
        detail = (f' test_MAE={mae:.4f} acc3%={acc:.1%}' if mae is not None else ' test=n/a')
    else:
        detail = ''
    right = f'epoch={epoch}/{epochs} step={step}/{steps} {100*step/steps:.0f}%'
    if scan is not None:
        seen, total, skipped = scan
        right = f'epoch={epoch}/{epochs} step={step} scan={seen}/{total} skipped={skipped}'
    if len(left + detail + right) + 2 <= width or not tty:
        left += detail
    gap = max(1, width-len(left)-len(right)) if tty else 2
    line = left + ' '*gap + right
    last = metrics is not None and epoch == epochs
    print(('\r' if tty else '') + line, end='\n' if last or not tty else '', flush=True)


@torch.no_grad()
def tile_spread(pred, gt, valid):
    """Mean within-window standard deviations and bias. No per-batch GPU scalar read."""
    count = valid.sum(dim=(1, 2)).clamp_min(1)
    def moments(z):
        z = z.detach().float().masked_fill(~valid, 0)
        mean = z.sum(dim=(1, 2)) / count
        variance = (z - mean[:, None, None]).square().masked_fill(~valid, 0).sum(dim=(1, 2)) / count
        return mean, variance.sqrt()
    pm, ps = moments(pred)
    gm, gs = moments(gt)
    return torch.stack((ps.mean(), gs.mean(), (pm-gm).mean()))


def update_weights(net, opt, scaler, amp, pending, accum):
    """Mean gradient over the actual number of microbatches, then clip once."""
    if pending < accum:
        for p in net.parameters():
            if p.grad is not None:
                p.grad.mul_(accum / pending)
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=not amp)
    scaler.step(opt)
    scaler.update()
    return norm.detach()


def add_corr_terms(terms, pred, gt, valid, aux, c, *, texture_pair=None):
    from psf_losses import corr_losses, texture_consistency
    extra = corr_losses(pred, gt, valid, aux, c)
    terms.update(extra)
    terms['loss'] = (terms['loss'] + c.get('psf_flat_weight', .3)*extra['flat_l1']
                     + c.get('psf_multiscale_weight', .25)*extra['multiscale_l1']
                     + c.get('psf_bin_weight', .1)*extra['bin_ce'])
    if texture_pair is not None:
        terms['texture_l1'] = texture_consistency(*texture_pair)
        terms['loss'] = terms['loss'] + c['psf_texture_weight'] * terms['texture_l1']


def train(c):
    validate_spatial(c, training=True)
    native = tiled(c)
    batches_per_frame = c.get('train_batches_per_frame', 1) if native else 1
    accum = c.get('tile_accum_steps', 1) if native else 1
    if native:
        print(f"[tiles] tile_hw={c['tile_hw']} overlap_hw={c['overlap_hw']} "
              f"batch_size={c['batch_size']} batches/frame={batches_per_frame} accum={accum} "
              f"overlap_loss_weight={c.get('overlap_loss_weight', .05)} sensor_xy={c['use_coordinate_prior']} "
              f"center_crop_hw={c['center_crop_hw']}", flush=True)
        if c.get('use_global_depth'):
            print(f"[global] shared {c.get('depth_backend','da')}, max_side={c['global_max_side']} grid={c['global_grid_hw']} "
                  f"blend={c['global_blend']} global_loss_weight={c['global_loss_weight']}", flush=True)
    export_every = c.get('test_export_every', 1)
    if type(export_every) is not int or export_every < 1:
        raise ValueError('test_export_every must be a positive integer')
    preview_every = c.get('train_save_every', 200)
    eval_every = c.get('train_eval_every', 5)
    for key, value in [('train_save_every', preview_every), ('train_eval_every', eval_every)]:
        if type(value) is not int or value < 0:
            raise ValueError(f'{key} must be a nonnegative integer (0 disables it)')
    limit = c.get('train_eval_max_frames')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('train_eval_max_frames must be None or a positive integer')
    if type(c.get('test_save_npz', True)) is not bool:
        raise ValueError('test_save_npz must be True or False')
    profile_limit = c.get('profile_train_steps', 0)
    per_epoch_limit = c.get('profile_tile_steps_per_epoch', 0) if native else 0
    if type(per_epoch_limit) is not int or per_epoch_limit < 0:
        raise ValueError('profile_tile_steps_per_epoch must be a nonnegative integer')
    if type(profile_limit) is not int or profile_limit < 0:
        raise ValueError('profile_train_steps must be a nonnegative integer')
    profiled = 0
    threshold = train_depth_threshold(c)
    rows, skipped_at_prepare = training_records(c)
    raw_input = c.get('training_input', 'prepared') == 'raw'
    sample_online = raw_input or c['phase_mask_mode'] == 'learned'
    pairs = paired_files(c['val_y'], c['val_depth'], config=c)
    run = Path(c['output']) / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    (run / 'checkpoints').mkdir(parents=True)
    audit_enabled = c.get('dataset_audit', True)
    skipped_val = []
    if audit_enabled:
        train_audit = audit_training_rows(rows, c, raw_input)
        val_audit = [audit_pair(y, z, c, training=False) for y, z in pairs]
        report = write_audit(run, c, dict(train=train_audit + skipped_at_prepare, val=val_audit))
        rows = [row for row, info in zip(rows, train_audit) if keep_training_frame(info, threshold)]
        pairs = [pair for pair, info in zip(pairs, val_audit) if keep_training_frame(info, threshold)]
        skipped_val = report['splits']['val']['skipped_frames']
    no_supervision = f'整个训练集没有满足范围内占比 ≥ {threshold:g}% 且含有效监督点的帧。请核对单位、深度范围及裁剪，或运行 python depth_audit.py'
    if not rows:
        raise ValueError(no_supervision)
    check_split_overlap(rows, pairs, c, raw_input, audit_enabled)
    paired_textures = c.get('psf_texture_weight', 0.) > 0
    if paired_textures:
        from texture_pairs import prepare_texture_pairs
        alternate = prepare_texture_pairs(rows, pairs, c)
        check_split_overlap(alternate, pairs, c, raw=True, prefiltered=True)
    screen_path, reused = None, False
    if native and raw_input and not audit_enabled:
        screen_path, reused = load_train_filter(rows, c)
        print(f"[filter] candidates={len(rows)} range=[{c['depth_min']}, {c['depth_max']}] m "
              f"min={threshold:g}% cache_hit={reused}", flush=True)
    torch.manual_seed(c['seed'])
    device = torch.device(c['device'])
    net = DepthModel(c).to(device)
    report = net.weight_load
    (run / 'weight_load.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    for key, detail in report['details'].items():
        print(f"加载 {key}: 匹配 {len(detail['loaded'])}，缺少 {len(detail['missing'])}，"
              f"额外 {len(detail['unexpected'])}，形状不同 {len(detail['shape_mismatch'])}，"
              f"不兼容 {len(detail['incompatible'])}。{report['sources'][key]}", flush=True)
    print(f"{net.backend.upper()} 初始化来源：{report[f'final_{net.backend}_source']}，逐项来源见 weight_load.json", flush=True)
    opt = optimizer_for(net, c)
    # GradScaler can skip an optimizer call even when a batch reached backward.
    completed_updates = 0

    def count_update(optimizer, args, kwargs):
        nonlocal completed_updates
        completed_updates += 1

    opt.register_step_post_hook(count_update)
    params = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"[model] backend={net.backend} class={type(getattr(net, net.backend)).__name__} "
          f"trainable={trainable:,}/{params:,} device={device} "
          f"lr={[group['lr'] for group in opt.param_groups]}", flush=True)
    if native:
        print(f"[data] tile_mmap={c.get('tile_mmap', False)} tile_read_mode={c.get('tile_read_mode', 'mmap')} "
              f"prefetch={c.get('train_prefetch', False)} train_depth_policy={c.get('train_depth_policy','ignore')} "
              f"metrics=in_range_only", flush=True)
    if net.backend == 'psf_lite':
        print(f"[psf_lite] width={c.get('psf_lite_width', 16)} "
              f"contrast_gain={net.psf_lite.contrast_gain}", flush=True)
    use_aux = net.backend in ('psf_corr', 'psf_dpt')
    fusion = getattr(net, 'phase_fusion', None) is not None
    if fusion:
        print(f"[phase fusion] DPT={net.phase_fusion.features} width={net.phase_fusion.width} "
              f"correlation={net.phase_fusion.bank is not None} sensor_xy={net.coord_embed is not None} "
              f"stripe_rows={net.phase_refine_rows} halo={net.phase_fusion.halo} "
              f"aux_weight={c.get('phase_aux_weight', .1)} train_depth_policy={c.get('train_depth_policy','ignore')}",
              flush=True)
    if use_aux:
        predictor = getattr(net, net.backend)
        bank = predictor.encoder.bank
        cues = f"lags={bank.lags} noise_floor={bank.noise_floor}" if bank is not None else 'correlation=off'
        print(f"[{net.backend}] {cues} bins={predictor.decoder.centres.numel()} "
              f"paired_textures={paired_textures}", flush=True)
    if c.get('checkpoint'):
        print('[weights] 仅使用模型权重，AdamW 状态、学习率调度、采样轮次重新开始。', flush=True)
    scheduler = make_scheduler(opt, c)
    amp, dtype, scaler = make_amp(c, device)
    phase_shapes = set()
    for epoch in range(1, c['epochs'] + 1):
        began = perf_counter()
        seconds = dict(preview=0., checkpoint=0., validation=0., train_eval=0., real=0.)
        host = dict(read_wait=0., tile_prepare=0.)
        profiled_before = profiled
        mapped_updates = previews = train_eval_frames = 0
        read_modes = dict(full=0, bands=0, mmap=0)
        band_bytes = band_calls = 0
        spread = torch.zeros(3, device=device)
        pending = attempts = 0
        before_epoch = completed_updates
        grad_stats = torch.zeros(3, device=device)
        old_switches = [m.logits.detach()>0 for m in net.mask.stages] if net.mask is not None else []

        def finish_update(count):
            norm = update_weights(net, opt, scaler, amp, count, accum)
            finite = torch.isfinite(norm)
            grad_stats.add_(torch.stack((torch.where(finite, norm, 0.), finite & (norm > 1), ~finite)))

        train_folder = run/'train'/f'epoch{epoch:03d}'
        net.train()
        empty_indices = set()
        step = 0
        sums = {}
        tile_count = pair_count = valid_visits = total_visits = 0
        order = torch.randperm(len(rows)).tolist()
        check_frame = not audit_enabled and epoch == 1
        source_count = len(rows)
        seen = 0
        last_idx = None
        last_loss = None
        for idx, frame, read_wait in training_batches(rows, order, c, raw_input, check_frame, threshold, epoch):
            host['read_wait'] += read_wait
            if idx != last_idx:
                seen += 1
                last_idx = idx
            if frame is None:
                empty_indices.add(idx)
                if sys.stdout.isatty():
                    show_progress(epoch, c['epochs'], step, source_count*batches_per_frame,
                                  None if last_loss is None else last_loss.item(),
                                  scan=(seen, source_count, len(empty_indices)))
                continue
            timer = TrainingStepTimer(device, read_wait) if profiled < profile_limit or step < per_epoch_limit else None
            if native:
                host['tile_prepare'] += frame[3]['tile_prepare_s']
                mapped_updates += is_mapped_frame(frame[3]['source_frame'])
                io = frame[3]['tile_io']
                read_modes[io['mode']] += 1
                band_bytes += io['read_bytes'] or 0
                band_calls += io['read_calls'] or 0
                if timer:
                    timer.times['tile_prepare'] = frame[3]['tile_prepare_s']
            y, gt, valid = (torch.from_numpy(a).to(device) for a in frame[:3])
            if raw_input:
                meta = frame[3]
                hw = tuple(y.shape[-2:])
                if paired_textures:
                    other_y, joint = (torch.from_numpy(a).to(device) for a in meta['texture_pair'])
                if c.get('use_global_depth'):
                    overview, mass, coverage = (t.to(device) for t in meta['overview'])
            else:
                hw = tuple(rows[idx]['hw'])
                coords = torch.from_numpy(frame[3]).to(device)
                if sample_online:
                    y = restore(y, coords, hw)
                gt = restore(gt, coords, hw)
                valid = restore(valid, coords, hw)
            step += 1
            if not native and hw not in phase_shapes:
                phase_shapes.add(hw)
                plan = phase_plan(hw, net.grid_xy)
                print(f"[phase] frame_hw={hw} mode={net.mask_mode} grid_xy={net.grid_xy} "
                      f"parts={plan['parts']} part_hw={plan['part_hw']} batch_size={c['batch_size']} "
                      f"checkpoint_activations={net.checkpoint_activations} "
                      f"output_hw={hw} (one full-frame loss/update)", flush=True)
            if pending == 0:
                opt.zero_grad(set_to_none=True)
            if timer:
                timer.mark('transfer_and_prepare')
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                if native:
                    starts = meta['window_origins_yx']
                    if use_aux:
                        pred, aux = net.forward_tiles(y, starts, meta['sensor_hw'], return_aux=True)
                        # Compare two native predictions before any global correction.
                        # The alternate image never sees an overview of the first scene.
                        texture_pair = None
                        if paired_textures:
                            second = net.forward_tiles(other_y, starts, meta['sensor_hw'])
                            texture_pair = (pred, second, joint)
                    else:
                        pred = net.forward_tiles(y, starts, meta['sensor_hw'])
                    if c.get('use_global_depth'):
                        origin = meta['sensor_origin_yx']
                        coarse = net.forward_global(overview, meta['hw'], origin, meta['sensor_hw'])
                        pred = fuse_depth(pred, coarse, meta['hw'], origin, starts, c)
                elif fusion:
                    pred, phase_base = net.forward_frame(y, c['batch_size'], return_aux=True,
                                                         sensor_origin_yx=meta['sensor_origin_yx'],
                                                         sensor_hw=meta['sensor_hw'])
                elif sample_online:
                    pred = net.forward_frame(y, c['batch_size'])
                else:
                    pred = net(y, coords, hw, c['batch_size'])
            if timer:
                timer.mark('forward')
            if native:
                terms = loss_terms(pred, gt, valid, c)
                if use_aux:
                    add_corr_terms(terms, pred, gt, valid, aux, c, texture_pair=texture_pair)
                spread.add_(tile_spread(pred, gt, valid))
                if c.get('use_global_depth'):
                    terms['global_l1'] = coarse_loss(coarse, mass, coverage)
                    terms['loss'] = terms['loss'] + c['global_loss_weight'] * terms['global_l1']
                tile_count += len(starts)
                valid_visits += int(np.count_nonzero(frame[2]))
                total_visits += frame[2].size
                weight = c.get('overlap_loss_weight', .05)
                if weight > 0:
                    pair_count += len(starts) // 2
                    terms['overlap_l1'] = overlap_loss(pred, valid, starts)
                    terms['loss'] = terms['loss'] + weight * terms['overlap_l1']
            else:
                terms = loss_terms(pred[None], gt[None], valid[None], c)
                if fusion:
                    coarse_l1 = (phase_base - gt).abs().masked_fill(~valid, 0.).sum() / valid.sum()
                    terms['phase_base_l1'] = coarse_l1
                    terms['loss'] = terms['loss'] + c.get('phase_aux_weight', .1)*coarse_l1
                    terms['phase_correction_mae_m'] = (pred.detach()-phase_base.detach()).abs().mean()
            for name, value in terms.items():
                sums[name] = sums.get(name, 0.) + value.detach()
            if timer:
                timer.mark('loss')
            scaler.scale(terms['loss'] / accum if accum > 1 else terms['loss']).backward()
            pending += 1
            if timer:
                timer.mark('backward')
            if pending == accum or (seen == source_count and step % batches_per_frame == 0):
                finish_update(pending)
                attempts += 1
                pending = 0
            if timer:
                timer.mark('optimizer')
            last_loss = terms['loss'].detach()
            if sys.stdout.isatty():
                show_progress(epoch, c['epochs'], step, source_count*batches_per_frame, last_loss.item(),
                              scan=(seen, source_count, len(empty_indices)) if check_frame else None)
            if preview_every and (step == 1 or step % preview_every == 0):
                with _timed(seconds, 'preview', device):
                    preview_training_frame(net, c, device, train_folder, epoch, step, rows[idx], frame)
                previews += 1
            if timer:
                timer.mark('progress_and_preview')
                profiled += 1
                a, b = (1, 1) if native else net.grid_xy
                n = len(starts) if native else a*b
                ph, pw = (hw[0]+b-1)//b, (hw[1]+a-1)//a
                chunk = c['batch_size']
                chunks = (n + chunk - 1) // chunk
                record = dict(epoch=epoch, step=step, hw=hw, phase_grid_xy=net.grid_xy,
                              parts=n, part_hw=[ph, pw], depth_backend=net.backend,
                              batch_size=chunk, model_chunks=chunks, freeze_encoder=c['freeze_encoder'],
                              phase_mask_mode=c['phase_mask_mode'], use_refiner=c['use_refiner'],
                              device=str(device), amp=amp,
                              prefetch=c.get('train_prefetch', False), seconds=timer.times,
                              total_s=sum(timer.times.values()))
                record[f'freeze_{net.backend}'] = net.freeze_depth
                if not native:
                    record.update(spatial_mode='phase', phase_arch=c.get('phase_arch', 'legacy'))
                    if fusion:
                        record.update(sensor_hw=meta['sensor_hw'], sensor_origin_yx=meta['sensor_origin_yx'])
                if native:
                    # Worker crop time can overlap both the previous update and
                    # read_wait. Only the observed main-thread wait counts here.
                    if record['prefetch']:
                        record['total_s'] -= timer.times['tile_prepare']
                    record.pop('phase_grid_xy')
                    record.pop('phase_mask_mode')
                    record.update(spatial_mode='tiles', sensor_hw=meta['sensor_hw'],
                                  tile_io=io, accumulation_steps=accum, optimizer_step=(pending == 0),
                                  tile_mmap_used=is_mapped_frame(meta['source_frame']),
                                  window_origins_yx=starts, frame_hw=meta['hw'])
                    if c.get('use_global_depth'):
                        record.update(global_hw=list(overview.shape), global_passes=1)
                record[f'checkpoint_{net.backend}_activations'] = net.checkpoint_activations
                if net.backend == 'da':
                    record.update(encoder=c['encoder'], da_chunks=chunks,
                                  spatial_tokens_per_part=((ph+13)//14)*((pw+13)//14))
                elif net.backend == 'yolo':
                    record['yolo_size'] = c['yolo_size']
                elif net.backend == 'psf_lite':
                    record['psf_lite_width'] = c.get('psf_lite_width', 16)
                elif use_aux:
                    key = f'{net.backend}_width'
                    record[key] = c.get(key, 32 if net.backend == 'psf_dpt' else 16)
                    record.update(psf_depth_bins=predictor.decoder.centres.numel(),
                                  paired_textures=paired_textures)
                if device.type == 'cuda':
                    record.update(gpu=torch.cuda.get_device_name(device),
                                  device_total_mib=torch.cuda.get_device_properties(device).total_memory/2**20,
                                  peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20)
                with (run / 'train_timing.jsonl').open('a', encoding='utf8') as stream:
                    stream.write(json.dumps(record) + '\n')
        if pending:
            # Final file(s) may have been rejected during the first epoch.
            finish_update(pending)
            attempts += 1
        if check_frame and native and raw_input:
            save_train_filter(run, rows, c, screen_path, reused)
        if not audit_enabled and epoch == 1 and (empty_indices or skipped_at_prepare):
            skipped = [r['source'] for r in skipped_at_prepare]
            for i in sorted(empty_indices):
                row = rows[i]
                skipped.append(str(row['depth'] if raw_input else row.get('depth_source', row['file'])))
            (run / 'skipped_train.json').write_text(json.dumps(skipped, indent=2), encoding='utf8')
        if empty_indices:
            rows = [row for i, row in enumerate(rows) if i not in empty_indices]
        if not rows or not step:
            raise ValueError(no_supervision)
        completed = completed_updates - before_epoch
        if native:
            pred_std, gt_std, bias = (spread/step).tolist()
            norm_sum, clipped, nonfinite = grad_stats.tolist()
            summary = dict(epoch=epoch, updates=step, windows=tile_count, overlapping_pairs=pair_count,
                           train_depth_policy=c.get('train_depth_policy', 'ignore'),
                           optimizer_steps=completed, optimizer_skipped=attempts-completed,
                           mean_tile_pred_std_m=pred_std, mean_tile_gt_std_m=gt_std, mean_tile_bias_m=bias,
                           optimizer_attempts=attempts, nonfinite_grad_norms=int(nonfinite),
                           mean_grad_norm_before_clip=norm_sum/(attempts-nonfinite) if attempts > nonfinite else None,
                           grad_clipped_fraction=clipped/(attempts-nonfinite) if attempts > nonfinite else None,
                           window_supervised_fraction=valid_visits/total_visits,
                           **{key: value.item()/step for key, value in sums.items()})
            with (run / 'tile_training.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(summary, allow_nan=False) + '\n')
        else:
            norm_sum, clipped, nonfinite = grad_stats.tolist()
            phase_log = dict(epoch=epoch, updates=step, optimizer_steps=completed,
                             optimizer_skipped=attempts-completed, phase_arch=c.get('phase_arch', 'legacy'),
                             phase_grid_xy=net.grid_xy, phase_mask_mode=net.mask_mode,
                             train_depth_policy=c.get('train_depth_policy', 'ignore'),
                             lr=[g['lr'] for g in opt.param_groups], nonfinite_grad_norms=int(nonfinite),
                             mean_grad_norm_before_clip=norm_sum/(attempts-nonfinite) if attempts>nonfinite else None,
                             grad_clipped_fraction=clipped/(attempts-nonfinite) if attempts>nonfinite else None,
                             **{k: v.item()/step for k, v in sums.items()})
            if old_switches:
                changed = [(m.logits.detach()>0) != old for m, old in zip(net.mask.stages, old_switches)]
                phase_log['mask_switch_change_fraction'] = float(
                    sum(v.sum() for v in changed) / sum(v.numel() for v in changed))
            with (run/'phase_training.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(phase_log, allow_nan=False) + '\n')
        # The existing scalar read also waits for the final GPU update.
        mean_loss = sums['loss'].item()/step
        seconds['training'] = perf_counter() - began - seconds['preview']
        path = run / 'checkpoints' / f'epoch_{epoch:03d}.pt'
        with _timed(seconds, 'checkpoint'):
            torch.save(dict(model=net.state_dict(), config=c, rule=sampling_rule(c), epoch=epoch), path)
        export = epoch == c['epochs'] or epoch % export_every == 0
        with _timed(seconds, 'validation'):
            result = evaluate(net, c, pairs, run/'test'/f'epoch{epoch:03d}', device, epoch,
                              skipped_frames=skipped_val, export_images=export)
        rates = update_scheduler(scheduler, opt, c, result)
        with (run/'learning_rates.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(epoch=epoch, **rates), allow_nan=False) + '\n')
        if rates['reduced']:
            print(f"\n[plateau] epoch={epoch} {rates['metric']}={rates['metric_value']:.6g} "
                  f"lr={rates['lr_before']} -> {rates['lr_after']}", flush=True)
        if not audit_enabled and epoch == 1:
            skipped_val = result['skipped_frames']
            excluded = set(skipped_val)
            pairs = [pair for pair in pairs if str(pair[1]) not in excluded]
        if eval_every and epoch % eval_every == 0:
            with _timed(seconds, 'train_eval'):
                evaluated = evaluate_training(net, c, rows, train_folder, device, epoch)
                train_eval_frames = evaluated['evaluation']['retained_frames']
                del evaluated
        show_progress(epoch, c['epochs'], step, step, mean_loss, result)
        if c['real_each_epoch']:
            with _timed(seconds, 'real'):
                run_real(net, c, run/'real'/f'epoch{epoch:03d}', device)
        total = perf_counter() - began
        seconds['other'] = total - sum(seconds.values())
        # CPU waits/preparation are included in training and can overlap GPU work.
        # With prefetch off, tile selection runs on the training thread *after*
        # read_wait. With prefetch on, the worker already includes selection.
        input_blocked = host['read_wait'] + (0 if c.get('train_prefetch', False) else host['tile_prepare'])
        timing = dict(epoch=epoch, depth_backend=net.backend, spatial_mode='tiles' if native else 'phase',
                      parameters=params, trainable=trainable, device=str(device), amp=amp,
                      optimizer_steps=completed, optimizer_skipped=attempts-completed,
                      train_prefetch=c.get('train_prefetch', False), optimizer_attempts=attempts,
                      scanned_frames=seen, skipped_frames=len(empty_indices), tile_read_batches=read_modes,
                      bands_bytes=band_bytes, bands_read_calls=band_calls, filter_cache_hit=check_frame and reused,
                      total_s=total, seconds=seconds, training_host_s=host, train_frames=len(rows),
                      input_blocked_s=input_blocked,
                      updates=step, profiled_steps=profiled-profiled_before, mapped_updates=mapped_updates,
                      preview_frames=previews, validation_frames=result['evaluation']['retained_frames'],
                      validation_export=export, train_eval_frames=train_eval_frames)
        with (run/'epoch_timing.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(timing, allow_nan=False) + '\n')
    return run


if __name__ == '__main__':
    train(SETTINGS)
