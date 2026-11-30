"""Train depth only. A shuffled training example contains one complete fixed partition."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from time import perf_counter
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from data import TIFF_EXT, configured_extensions, paired_files, read_pair, keep_training_frame, train_depth_threshold
from evaluate import evaluate
from depth_audit import audit_pair, write_audit
from metrics import loss_terms, make_amp
from model import DepthModel
from outputs import save_result
from prepare_dataset import digest, signature
from reconstruct_real import geometry, run_real, sampling_rule
from sampling import LEGACY_RULE, RULE, restore
from settings import SETTINGS


def optimizer_for(net, c):
    groups = []
    encoder, decoder = net.encoder_decoder()
    for module, lr in ((encoder, c['lr_encoder']), (decoder, c['lr_decoder']),
                       (net.coord_embed, c['lr_extra']), (net.refiner, c['lr_extra'])):
        if module is not None:
            params = [p for p in module.parameters() if p.requires_grad]
            if params:
                groups.append(dict(params=params, lr=lr))
    if net.calibration is not None:
        groups.append(dict(params=net.calibration.parameters(), lr=c['lr_calibration'], weight_decay=0.))
    if net.mask is not None:
        params = list(net.mask.parameters())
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
    if manifest['rule'] not in (LEGACY_RULE, RULE) or saved != signature(c):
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


def check_split_overlap(rows, pairs, c, raw, prefiltered):
    # Identical file contents must have equal lengths. Decode labels only when
    # a byte-for-byte match could involve a frame excluded from supervision.
    sizes = {image.stat().st_size for image, _ in pairs}
    matches = {}
    candidate_sizes = set() if raw else sizes
    for row in rows:
        if raw:
            size = row['image'].stat().st_size
            if size not in sizes:
                continue
            candidate_sizes.add(size)
            key = digest(row['image'])
        else:
            key = row['sha256']
        matches.setdefault(key, []).append(row)
    if not matches:
        return
    for image, depth in pairs:
        if image.stat().st_size not in candidate_sizes:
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
        frame = read_pair(row['image'], row['depth'], c, training=True)
        return None if filter_frame and not keep_training_frame(frame[3], threshold) else frame
    with np.load(Path(c['prepared_dir']) / row['file']) as data:
        valid = data['valid']
        if filter_frame and not keep_training_frame(cached_frame_info(row, c, valid), threshold):
            return None
        return data['y'], data['depth'], valid, data['coords_yx']


def training_frames(rows, order, c, raw, filter_frame, threshold):
    """Yield in shuffle order, optionally overlapping one CPU read with training."""
    def load(idx):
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


class TrainingStepTimer:
    def __init__(self, device, read_wait):
        self.device = device
        self.times = dict(read_wait=read_wait)
        self.synchronize()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        self.start = perf_counter()

    def synchronize(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elif self.device.type == 'mps':
            torch.mps.synchronize()

    def mark(self, stage):
        self.synchronize()
        now = perf_counter()
        self.times[stage] = now - self.start
        self.start = now


def show_progress(epoch, epochs, step, steps, loss, metrics=None):
    tty = sys.stdout.isatty()
    if not tty and metrics is None:
        return
    width = max(1, shutil.get_terminal_size((100, 24)).columns - 1)
    left = f'loss={loss:.6f}'
    if metrics is not None:
        mae, acc = metrics['mae_m'], metrics['accuracy_3pct']
        detail = (f' test_MAE={mae:.4f} acc3%={acc:.1%}' if mae is not None else ' test=n/a')
    else:
        detail = ''
    right = f'epoch={epoch}/{epochs} frame={step}/{steps} {100*step/steps:.0f}%'
    if len(left + detail + right) + 2 <= width or not tty:
        left += detail
    gap = max(1, width-len(left)-len(right)) if tty else 2
    line = left + ' '*gap + right
    last = metrics is not None and epoch == epochs
    print(('\r' if tty else '') + line, end='\n' if last or not tty else '', flush=True)


def train(c):
    export_every = c.get('test_export_every', 1)
    if type(export_every) is not int or export_every < 1:
        raise ValueError('test_export_every must be a positive integer')
    profile_limit = c.get('profile_train_steps', 0)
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
    amp, dtype, scaler = make_amp(c, device)
    for epoch in range(1, c['epochs'] + 1):
        net.train()
        empty_indices = set()
        step = 0
        order = torch.randperm(len(rows)).tolist()
        check_frame = not audit_enabled and epoch == 1
        for idx, frame, read_wait in training_frames(rows, order, c, raw_input, check_frame, threshold):
            if frame is None:
                empty_indices.add(idx)
                continue
            timer = TrainingStepTimer(device, read_wait) if profiled < profile_limit else None
            y, gt, valid = (torch.from_numpy(a).to(device) for a in frame[:3])
            if raw_input:
                meta = frame[3]
                hw = tuple(y.shape)
            else:
                hw = tuple(rows[idx]['hw'])
                coords = torch.from_numpy(frame[3]).to(device)
                if sample_online:
                    y = restore(y, coords, hw)
                gt = restore(gt, coords, hw)
                valid = restore(valid, coords, hw)
            step += 1
            opt.zero_grad(set_to_none=True)
            if timer:
                timer.mark('transfer_and_prepare')
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                if sample_online:
                    pred = net.forward_frame(y, c['batch_size'])
                else:
                    pred = net(y, coords, hw, c['batch_size'])
            if timer:
                timer.mark('forward')
            terms = loss_terms(pred[None], gt[None], valid[None], c)
            if timer:
                timer.mark('loss')
            scaler.scale(terms['loss']).backward()
            if timer:
                timer.mark('backward')
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=not amp)
            scaler.step(opt)
            scaler.update()
            if timer:
                timer.mark('optimizer')
            last_loss = terms['loss'].detach()
            if sys.stdout.isatty():
                show_progress(epoch, c['epochs'], step, len(rows)-len(empty_indices), last_loss.item())
            if step == 1 or step % c['train_save_every'] == 0:
                raw = (y if sample_online else restore(y, coords, hw)).cpu().numpy()
                save_result(run/'train', f'epoch{epoch:03d}_iter{step:06d}', raw,
                            pred.detach().cpu().numpy(), geometry(raw, c, meta if raw_input else None), c, gt.cpu().numpy(), save_arrays=False)
            if timer:
                timer.mark('progress_and_preview')
                profiled += 1
                a, b = net.grid_xy
                n = a*b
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
                record[f'checkpoint_{net.backend}_activations'] = net.checkpoint_activations
                if net.backend == 'da':
                    record.update(encoder=c['encoder'], da_chunks=chunks,
                                  spatial_tokens_per_part=((ph+13)//14)*((pw+13)//14))
                else:
                    record['yolo_size'] = c['yolo_size']
                if device.type == 'cuda':
                    record.update(gpu=torch.cuda.get_device_name(device),
                                  device_total_mib=torch.cuda.get_device_properties(device).total_memory/2**20,
                                  peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20)
                with (run / 'train_timing.jsonl').open('a', encoding='utf8') as stream:
                    stream.write(json.dumps(record) + '\n')
        if not audit_enabled and epoch == 1 and (empty_indices or skipped_at_prepare):
            skipped = [r['source'] for r in skipped_at_prepare]
            for i in sorted(empty_indices):
                row = rows[i]
                skipped.append(str(row['depth'] if raw_input else row.get('depth_source', row['file'])))
            (run / 'skipped_train.json').write_text(json.dumps(skipped, indent=2), encoding='utf8')
        if empty_indices:
            rows = [row for i, row in enumerate(rows) if i not in empty_indices]
        if not rows:
            raise ValueError(no_supervision)
        path = run / 'checkpoints' / f'epoch_{epoch:03d}.pt'
        torch.save(dict(model=net.state_dict(), config=c, rule=sampling_rule(c), epoch=epoch), path)
        result = evaluate(net, c, pairs, run/'test'/f'epoch{epoch:03d}', device, epoch,
                          skipped_frames=skipped_val, export_images=epoch == c['epochs'] or epoch % export_every == 0)
        if not audit_enabled and epoch == 1:
            skipped_val = result['skipped_frames']
            excluded = set(skipped_val)
            pairs = [pair for pair in pairs if str(pair[1]) not in excluded]
        show_progress(epoch, c['epochs'], len(rows), len(rows), last_loss.item(), result)
        if c['real_each_epoch']:
            run_real(net, c, run/'real'/f'epoch{epoch:03d}', device)
    return run


if __name__ == '__main__':
    train(SETTINGS)
