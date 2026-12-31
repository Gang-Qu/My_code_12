"""One optimizer update per full training ROI. No seam in packed space is used as a label."""
from random import Random
from time import perf_counter

import torch

from data import train_depth_threshold
from lr_schedule import make_scheduler, update_scheduler
from metrics import loss_terms
from outputs import save_result
from tiles_global_reference.frames import training_frames
from tiles_region_joint.run_tiles import _save, _log
from .evaluation import evaluate
from .local_decode import select_windows
from .reconstruction import decode_plan, predict_tensor, predict_stages
from .weights import VERSION, GEOMETRY


def _optimizer(net, c):
    encoder, decoder = [], []
    for name, p in net.named_parameters():
        if p.requires_grad:
            (encoder if name.startswith(('da.pretrained.', 'coord_embed.')) else decoder).append(p)
    groups = [dict(params=p, lr=c[key]) for p, key in
              ((encoder, 'lr_encoder'), (decoder, 'lr_decoder')) if p]
    if not groups:
        raise ValueError("No trainable DA parameters. Select train_da='decoder' or 'all'.")
    return torch.optim.AdamW(groups, weight_decay=c['weight_decay'])


def _epoch(net, c, device, pairs, out, epoch, opt, scaler):
    net.train()
    order = list(range(len(pairs)))
    Random(c['seed'] + epoch).shuffle(order)
    totals = dict(loss=0., depth_l1=0., depth_edge=0.)
    step, skipped = 0, []
    local = c['stage'] == 2 and c['random_local_decode']
    decoded, available, full_previews = 0, 0, 0
    threshold = train_depth_threshold(c)
    for n, (index, frame) in enumerate(training_frames(c, pairs, order), 1):
        if (frame['coverage_percent'] < threshold or not frame['valid'].any()):
            skipped.append(frame['name'])
            continue
        step += 1
        opt.zero_grad(set_to_none=True)
        ids, status = None, ''
        if c['stage'] == 2:
            layout = decode_plan(tuple((v+13)//14 for v in frame['y'].shape), c)
            count = len(layout['starts_y']) * len(layout['starts_x'])
            if local:
                ids = select_windows(frame['valid'], layout, c['train_decode_windows'], c['seed'], epoch, index)
            actual = count if ids is None else len(ids)
            decoded += actual
            available += count
            status = f' DPT {actual}/{count}'
        print(f"\r[epoch {epoch}] {n}/{len(order)} {frame['name']}  step {step}{status} ...", end='', flush=True)
        outputs = predict_tensor(net, frame, c, device, (c['stage'],), train_windows=ids)
        z = outputs[c['stage']]
        gt = torch.as_tensor(frame['gt'], device=device, dtype=torch.float32)
        ok = torch.as_tensor(frame['valid'], device=device, dtype=torch.bool)
        partial = 'train_coverage' in outputs
        if partial:
            ok = ok & outputs['train_coverage']
        del outputs
        terms = loss_terms(z[None], gt[None], ok[None], c)
        scaler.scale(terms['loss']).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), c['grad_clip'], error_if_nonfinite=not scaler.is_enabled())
        scaler.step(opt)
        scaler.update()
        numbers = {key: float(v.detach()) for key, v in terms.items()}
        for key, val in numbers.items():
            totals[key] += val
        print(f"\r[epoch {epoch}] {n}/{len(order)}  step {step}{status}  loss={numbers['loss']:.5f}  "
              f"L1={numbers['depth_l1']:.5f}  edge={numbers['depth_edge']:.5f}      ", end='', flush=True)
        every = c['train_save_every']
        del terms, gt, ok
        if every and (step == 1 or step % every == 0):
            folder = out/'train'/f'epoch{epoch:03d}'
            folder.mkdir(parents=True, exist_ok=True)
            if partial:
                # Never export holes as depth. Only previews require a full, post-update replay.
                opt.zero_grad(set_to_none=True)
                try:
                    preview = predict_stages(net, frame, c, device, (2,))[2]
                finally:
                    net.train()
                full_previews += 1
            else:
                preview = z.detach().cpu().numpy()
            save_result(folder, f"iter{step:06d}_{frame['name']}", frame['y'], preview,
                        {}, c, frame['gt'], measurement_valid=frame['measurement_valid'], save_arrays=False)
            del preview
        del z, frame
    print()
    if not step:
        raise ValueError('No train frame with valid depth. Check min_train_depth_percent and depth range.')
    opt.zero_grad(set_to_none=True)
    summary = dict(steps=step, skipped=skipped, **{k: v/step for k, v in totals.items()})
    if available:
        summary.update(random_local_decode=local, decoded_windows=decoded, total_windows=available,
                       decoded_fraction=decoded/available, full_preview_replays=full_previews)
    return summary


_RESUME_KEYS = ('train_da', 'lr_scheduler', 'plateau_metric', 'precision', 'seed',
                'lr_encoder', 'lr_decoder', 'weight_decay', 'plateau_patience', 'plateau_threshold',
                'plateau_factor', 'plateau_min_ratio', 'depth_min', 'depth_max', 'train_depth_policy',
                'depth_l1_weight', 'depth_edge_weight', 'center_crop_hw')


def train(net, arch, c, device, pairs, sim, real, out, state):
    opt = _optimizer(net, c)
    scheduler = make_scheduler(opt, c)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type=='cuda' and c['precision']=='float16')
    start, best = 1, float('inf')
    if state:
        if c['stage'] == 2:
            # Legacy trainer state always decoded all windows. Ignore the unused K in full mode.
            old_local = state.get('random_local_decode', False)
            if old_local != c['random_local_decode']:
                raise ValueError(f"resume conflict random_local_decode: checkpoint={old_local}, "
                                 f"current={c['random_local_decode']}. Use resume=False to transfer weights.")
            if old_local and state.get('train_decode_windows') != c['train_decode_windows']:
                raise ValueError(f"resume conflict train_decode_windows: checkpoint={state.get('train_decode_windows')}, "
                                 f"current={c['train_decode_windows']}. Use resume=False to change K.")
        for key in _RESUME_KEYS:
            if state[key] != c[key]:
                raise ValueError(f"resume conflict {key}: checkpoint={state[key]!r}, current={c[key]!r}. "
                                 "Set resume=False to start a new fine-tune.")
        start, best = state['epoch'] + 1, state['best']
        if start > c['epochs']:
            raise ValueError(f"epochs is the final epoch number. Need epochs >= {start}.")
        opt.load_state_dict(state['optimizer'])
        if scheduler is not None:
            scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['cpu_rng'])
        if device.type == 'cuda' and state['gpu_rng'] is not None:
            torch.cuda.set_rng_state(state['gpu_rng'], device)
        state.clear()
    for epoch in range(start, c['epochs'] + 1):
        tag = f'epoch{epoch:03d}'
        t = perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        summary = _epoch(net, c, device, pairs, out, epoch, opt, scaler)
        if device.type == 'cuda':
            summary['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device)/2**20
        elapsed = perf_counter() - t
        save = epoch % c['save_every'] == 0 or epoch == c['epochs']
        metrics = evaluate(net, c, device, sim, 'sim', out/'test'/tag, save, epoch=epoch)
        rates = update_scheduler(scheduler, opt, c, metrics)
        score = float(metrics['mae_m'])
        improved = score < best
        best = min(score, best)
        trainer = dict(epoch=epoch, best=best, optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                       random_local_decode=c['stage']==2 and c['random_local_decode'],
                       train_decode_windows=c['train_decode_windows'],
                       scheduler=scheduler.state_dict() if scheduler else None,
                       cpu_rng=torch.get_rng_state(),
                       gpu_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                       **{k:c[k] for k in _RESUME_KEYS})
        ck = dict(version=VERSION, stage=c['stage'], arch=arch, model=net.state_dict(),
                  geometry={k:c[k] for k in GEOMETRY}, trainer=trainer)
        _save(out/(tag+'.pt'), ck)
        if improved:
            _save(out/'best.pt', ck)
        _log(out/'learning_rates.jsonl', dict(epoch=epoch, **rates))
        _log(out/'history.jsonl', dict(epoch=epoch, training_s=elapsed, train=summary,
             validation={k:v for k,v in metrics.items() if isinstance(v, (float, int))}))
        print(f"[{tag}] stage={c['stage']} loss={summary['loss']:.5f}  test MAE={score:.4f} m  "
              f"within 3%={metrics['accuracy_3pct']:.2%}  best={best:.4f} m", flush=True)
        if c['real_every'] and epoch % c['real_every'] == 0:
            evaluate(net, c, device, real, 'real', out/'real'/tag, True, epoch=epoch)
        if c['train_eval_every'] and epoch % c['train_eval_every'] == 0:
            evaluate(net, c, device, pairs[:c['train_eval_max_frames']], 'train',
                     out/'train_metrics'/tag, False, epoch=epoch)
