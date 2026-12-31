"""Train one DA reconstruction with shared, image-specific native-scale evidence."""
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from data import train_depth_threshold
from global_depth import area_reduce, coarse_loss
from lr_schedule import make_scheduler, update_scheduler
from metrics import loss_terms
from model import load_matching_tensors
from outputs import save_result
from settings import SETTINGS as BASE
from tile_inference import tile_plan
from tile_training import training_windows, overlap_loss
from tiles_region_joint.network import boxes, training_groups, supervision
from tiles_region_joint.regions import region_loss
from tiles_region_joint.run_tiles import MODEL_KEYS, _clear, _log, _save
from .evaluation import evaluate
from .frames import training_frames
from .network import ReferenceTiles, predict
from .weights import build_base, load_base

VERSION = 'tiles-global-reference-v1'
REFERENCE = ('reference_layers','reference_width','reference_heads','reference_patch_hw','reference_grid_hw')
GLOBAL = ('use_global_depth','global_max_side','global_grid_hw','global_blend','global_loss_weight',
          'tile_bias_strength','tile_bias_limit_m')
RESTORE = MODEL_KEYS + REFERENCE + GLOBAL + ('pipeline',)
RESUME = ('train_tiles','train_joint_head','use_references','lr_scheduler','plateau_metric','precision')


def restore(c, device):
    path = Path(c['checkpoint'] or '').expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint={str(path)!r}: set an existing Tiles, Joint, DA or reference file")
    ck = torch.load(path, map_location='cpu', weights_only=True)
    current = ck.get('version') == VERSION
    if c['resume'] and not current:
        raise ValueError('Use resume=False for old checkpoints. Only a reference training run can resume.')
    if current:
        if c['weights_kind'] not in ('auto','reference') or c['pipeline'] not in ('auto',ck['geometry']['pipeline']):
            raise ValueError('Checkpoint type or pipeline conflicts with trained reference model. Use auto.')
        arch = ck['tiles_config']
        for key in RESTORE:
            if key in GLOBAL + ('tile_hw','overlap_hw') and c[key] is not None:
                if c['resume'] and c[key] != ck['geometry'][key]:
                    raise ValueError(f'resume=True requires saved {key}={ck["geometry"][key]}')
                continue
            c[key] = ck['geometry'][key]
        net = ReferenceTiles(build_base(c,arch),c)
        report = load_matching_tensors(net,ck['model'],strict=True,source=str(path))
        report.update(source=str(path.resolve()),weights_kind='reference',pipeline=c['pipeline'],
                      skipped_source_numel=0,reasons=[])
    else:
        base, arch, report = load_base(c,path,ck)
        for key in GLOBAL:
            if c[key] is None:
                c[key] = arch.get(key,BASE[key]) if c['pipeline']=='tiles' else BASE[key]
                if c['pipeline']=='joint' and key in ('use_global_depth','tile_bias_strength'):
                    c[key] = False if key=='use_global_depth' else 0.
        net = ReferenceTiles(base,c)
        report['reasons'].append('旧模型没有参考块编码和交叉注意力参数，门控初始化为零')
    if c['w_region'] is None:
        c['w_region'] = .20 if net.joint else 0.
    if not net.joint:
        previous = [arch.get(k) for k in ('depth_min','depth_max')]
        requested = [c['depth_min'],c['depth_max']]
        if None not in previous and previous != requested:
            print(f'[range] 旧权重监督范围 {previous} m，本次按 {requested} m 筛选真值。',flush=True)
    if arch.get('da_model_type','metric') == 'metric' and c['depth_max'] > arch['metric_max_depth']:
        print(f"[range] 当前 depth_max={c['depth_max']} 超出 DA 米制头上限 {arch['metric_max_depth']} m。",flush=True)
    if c['resume']:
        for key in RESUME:
            if c[key] != ck['trainer'][key]:
                raise ValueError(f'resume=True requires saved {key}={ck["trainer"][key]!r}, got {c[key]!r}')
    tile_plan(c['tile_hw'],c)
    total = sum(p.numel() for p in net.parameters())
    active = sum(p.numel() for p in net.parameters() if p.requires_grad)
    missing = total-report['loaded_numel']
    report.update(trainable_numel=active,total_numel=total,skipped_numel=missing,new_numel=missing,
                  geometry={k:c[k] for k in RESTORE})
    print(f"[reference] {c['pipeline']} | 已加载 {report['loaded_numel']:,}/{total:,} 参数 (numel)，"
          f"新增 {missing:,}，源端跳过 {report['skipped_source_numel']:,}，可训练 {active:,}。"
          f"{'。'.join(report['reasons'])}",flush=True)
    print(f"[geometry] tile={c['tile_hw']}, overlap={c['overlap_hw']}, references={c['use_references']}, "
          f"grid={c['reference_grid_hw']}, patch={c['reference_patch_hw']}, blocks={c['reference_layers']}",
          flush=True)
    if not current and c['use_references']:
        print('[init] 参考门控为零。直接推理用于对照，需训练才能使用新的全场信息。',flush=True)
    state = ck['trainer'] if c['resume'] else None
    return net.to(device),arch,report,state


def _optimizer(net,c):
    enc = set(net.tiles.da.pretrained.parameters())
    if net.tiles.coord_embed is not None:
        enc.update(net.tiles.coord_embed.parameters())
    local = set(net.tiles.parameters())
    ref = set(net.encoder.parameters()) | set(net.cross.parameters())
    groups = {k:[] for k in ('reference','encoder','decoder','head')}
    for p in net.parameters():
        if p.requires_grad:
            key = 'reference' if p in ref else 'encoder' if p in enc else 'decoder' if p in local else 'head'
            groups[key].append(p)
    specs = [dict(name=k,params=v,lr=c['lr_'+k]) for k,v in groups.items() if v]
    if not specs:
        raise ValueError('No trainable parameters. Enable references, train_joint_head or train_tiles.')
    return torch.optim.AdamW(specs,weight_decay=c['weight_decay'])


def _groups(net,valid,c,epoch,index):
    if net.joint:
        yield from training_groups(valid,c,epoch,index)
    else:
        for starts in training_windows(valid,c,epoch,index):
            edges = [(i,i+1) for i in range(0,len(starts)-1,2)] if c['overlap_loss_weight'] else []
            yield starts,edges


def objective(net, f, tensors, starts, edges, c, seed, op=None, clear=None):
    y,measured,gt,valid = tensors
    origin,sensor = f['origin_yx'],f['sensor_hw']
    absolute = [(origin[0]+r,origin[1]+s) for r,s in starts]
    h,w = size = tile_plan(y.shape,c)['tile_hw']
    target,ok = boxes(gt,starts,size),boxes(valid,starts,size)
    # Joint controls autocast inside its DA call. Keep graph solving and loss reductions in FP32.
    with torch.autocast(y.device.type,dtype=getattr(torch,c['precision']),
                        enabled=not net.joint and c['precision']!='float32'):
        pred,prior,scene,coarse = net(y,measured,origin,sensor,starts,edges,seed)
    pred = pred.float()
    terms = loss_terms(pred,target,ok,c)
    zero = pred.new_zeros(())
    overview = boundary = region = overlap = physical = zero
    if scene is not None:
        overview,boundary = supervision(scene,gt,valid,c)
    elif coarse is not None:
        shape = coarse.shape[-2:]
        overview = coarse_loss(coarse,area_reduce(gt.masked_fill(~valid,0.),shape),area_reduce(valid,shape))
    flat = [i for pair in edges for i in pair]
    positions = [absolute[i] for i in flat]
    if flat and c['overlap_loss_weight']:
        overlap = overlap_loss(pred[flat],ok[flat],positions)
        if prior is not None:
            overlap = .5*(overlap + overlap_loss(prior[flat],ok[flat],positions))
    if flat and c['w_region']:
        def crop(a):
            return np.stack([a[r:r+h,s:s+w] for r,s in starts])[flat]
        region,_ = region_loss(pred[flat],crop(f['gt']),crop(f['valid']),positions,c)
    stats = dict(rois=0)
    if clear is not None:
        source = torch.as_tensor(np.stack([clear[r:r+h,s:s+w] for r,s in starts]),device=y.device)
        physical,stats = op(pred,source,boxes(y,starts,size),target,ok,absolute,sensor,random.Random(seed))
    total = (terms['loss'] + c['overlap_loss_weight']*overlap + c['w_region']*region +
             (c['w_scene'] if net.joint else c['global_loss_weight'])*overview +
             c['w_boundary']*boundary + c['w_physics']*physical)
    if not torch.isfinite(total):
        raise FloatingPointError(f"{f['name']}: nonfinite objective at {starts}")
    values = dict(loss=total,depth_l1=terms['depth_l1'],depth_edge=terms['depth_edge'],overlap=overlap,
                  region=region,overview=overview,boundary=boundary,physics=physical)
    return total,dict(zip(values,torch.stack(list(values.values())).detach().tolist())),stats


def _step(net,opt,scaler,n,c):
    scaler.unscale_(opt)
    for p in net.parameters():
        if p.grad is not None:
            p.grad.div_(n)
    torch.nn.utils.clip_grad_norm_(net.parameters(),c['grad_clip'],error_if_nonfinite=not scaler.is_enabled())
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)


@torch.no_grad()
def _preview(net,c,device,out,f,epoch,step):
    folder = out/'train'/f'epoch{epoch:03d}'
    folder.mkdir(parents=True,exist_ok=True)
    net.eval()
    try:
        z,_,_ = predict(net,f,c,device)
        save_result(folder,f"epoch{epoch:03d}_iter{step:06d}_{f['name']}",f['y'],z,{},c,
                    f['gt'],measurement_valid=f['measurement_valid'],save_arrays=False)
    finally:
        net.train()


def _epoch(net,c,device,pairs,out,epoch,opt,scaler,op):
    net.train()
    order = list(range(len(pairs)))
    random.Random(c['seed']+epoch).shuffle(order)
    sums = {}
    step = pending = rois = skipped = 0
    opt.zero_grad(set_to_none=True)
    for count,(index,f) in enumerate(training_frames(c,pairs,order),1):
        if f['coverage_percent'] <= 0 or f['coverage_percent'] < train_depth_threshold(c):
            skipped += 1
            continue
        tensors = tuple(torch.as_tensor(f[k],device=device) for k in ('y','measurement_valid','gt','valid'))
        clear = None
        for group,(starts,edges) in enumerate(_groups(net,f['valid'],c,epoch,index)):
            seed = int(np.random.SeedSequence([c['seed'],epoch,index,group]).generate_state(1)[0])
            physics = op is not None and step % c['physics_every']==0
            if physics and clear is None:
                clear = _clear(c,op,f,pairs[index][0])
            total,values,stats = objective(net,f,tensors,starts,edges,c,seed,op,clear if physics else None)
            scaler.scale(total).backward()
            if physics:
                _log(out/'physics.jsonl',dict(epoch=epoch,step=step+1,name=f['name'],**stats))
                rois += stats['rois']
            step += 1
            pending += 1
            if pending == c['tile_accum_steps']:
                _step(net,opt,scaler,pending,c)
                pending = 0
            for k,v in values.items():
                sums[k] = sums.get(k,0.) + v
            print(f"\r[epoch {epoch}] loss={values['loss']:.5f} L1={values['depth_l1']:.5f} "
                  f"edge={values['depth_edge']:.5f} overlap={values['overlap']:.5f} "
                  f"step={step} frame={count}/{len(pairs)}   ",end='',flush=True)
            if c['train_save_every'] and (step==1 or step % c['train_save_every']==0):
                _preview(net,c,device,out,f,epoch,step)
        del tensors,clear,f
    print()
    if not step:
        raise ValueError('No supervised windows. Check training depth units, ROI and min_train_depth_percent.')
    if pending:
        _step(net,opt,scaler,pending,c)
    if op is not None and not rois:
        print('[physics] No usable physical ROI. Run physics_check to verify optical inputs.')
    return dict(steps=step,skipped_frames=skipped,physics_rois=rois,
                gate_mean_abs={k:v.gate.detach().abs().mean().item() for k,v in net.cross.items()},
                **{k:v/step for k,v in sums.items()})


def train(net,arch,c,device,pairs,sim,real,out,state,op):
    opt = _optimizer(net,c)
    scheduler = make_scheduler(opt,c)
    scaler = torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and c['precision']=='float16')
    start,best = 1,float('inf')
    if state is not None:
        opt.load_state_dict(state['optimizer'])
        if scheduler is not None:
            scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        start,best = state['epoch']+1,state['best']
        torch.set_rng_state(state['cpu_rng'])
        if device.type=='cuda' and state['gpu_rng'] is not None:
            torch.cuda.set_rng_state(state['gpu_rng'],device=device)
        if start > c['epochs']:
            raise ValueError(f"resume=True requires epochs >= {start} (target total)")
        state.clear()
        print(f'[resume] epoch {start}, learning rates {[g["lr"] for g in opt.param_groups]}',flush=True)
    for epoch in range(start,c['epochs']+1):
        tag = f'epoch{epoch:03d}'
        t = perf_counter()
        summary = _epoch(net,c,device,pairs,out,epoch,opt,scaler,op)
        elapsed = perf_counter()-t
        save = epoch % c['save_every']==0 or epoch==c['epochs']
        metrics = evaluate(net,c,device,sim,'sim',out/'test'/tag,save,epoch=epoch)
        rates = update_scheduler(scheduler,opt,c,metrics)
        score = float(metrics['mae_m'])
        improved = score < best
        best = min(score,best)
        trainer = dict(epoch=epoch,best=best,optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                       scheduler=scheduler.state_dict() if scheduler else None,
                       cpu_rng=torch.get_rng_state(),
                       gpu_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                       **{k:c[k] for k in RESUME})
        ck = dict(version=VERSION,tiles_config=arch,geometry={k:c[k] for k in RESTORE},
                  model=net.state_dict(),trainer=trainer)
        _save(out/(tag+'.pt'),ck)
        if improved:
            _save(out/'best.pt',ck)
        _log(out/'learning_rates.jsonl',dict(epoch=epoch,**rates))
        _log(out/'history.jsonl',dict(epoch=epoch,training_s=elapsed,train=summary,
                                      validation={k:v for k,v in metrics.items() if isinstance(v,(float,int))}))
        print(f"[{tag}] loss={summary['loss']:.5f}, test MAE={score:.4f} m, "
              f"within 3%={metrics['accuracy_3pct']:.2%}, best={best:.4f} m",flush=True)
        if c['real_every'] and epoch % c['real_every']==0:
            evaluate(net,c,device,real,'real',out/'real'/tag,True,epoch=epoch)
        if c['train_eval_every'] and epoch % c['train_eval_every']==0:
            m = c['train_eval_max_frames']
            sample = pairs if m is None else random.Random(c['seed']).sample(pairs,len(pairs))
            evaluate(net,c,device,sample,'train',out/'train_metrics'/tag,False,epoch=epoch,max_frames=m)
