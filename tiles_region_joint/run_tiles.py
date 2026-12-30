"""One Tiles checkpoint, global gray context, optional sparse optical supervision."""
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time
import uuid

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from settings import SETTINGS as BASE, tiled
from model import DepthModel, load_matching_tensors
from reconstruct_real import REAL_FLAT, load_checkpoint
from phase_guided_tiles.inputs import read_input
from optical_stage2.frames import list_frames
from tile_inference import tile_plan
from tile_training import overlap_loss
from metrics import loss_terms
from outputs import save_result
from tiles_region_joint import regions, clean, physics
from tiles_region_joint.network import GrayTiles, training_groups, boxes, supervision, predict
from tiles_region_joint.evaluation import Evaluation


SETTINGS = dict(
    REAL_FLAT,  # 实拍暗场和平场逐像素校正开关、路径见根目录 reconstruct_real.py
    mode='train',                          # train / sim / real / both / physics_check
    tiles_checkpoint=r'D:\reconstruction\tiles\best.pt',  # 首次训练只需已有完整 Tiles DA
    joint_checkpoint='',                   # 测试、续训或初始化新版网络。填写后优先于 tiles_checkpoint
    resume=False,
    train_y=r'D:\dataset\train\linear', train_depth=r'D:\dataset\train\depth_gt',
    val_y=r'D:\dataset\val\linear', val_depth=r'D:\dataset\val\depth_gt',
    real_dir=r'D:\dataset\real',
    output=str(Path(__file__).resolve().parent/'runs'),
    device='auto', precision='float32',     # CUDA 也可选 bfloat16 / float16，仅 DA 使用
    train_tiles='frozen',                   # frozen / decoder / all
    layout='quad',                         # quad 同帧 2×2，pair 两个相邻窗
    tile_micro_batch=2, inference_batch_size=1, train_batches_per_frame=1,
    tile_hw=None, overlap_hw=None,          # None 读取 Tiles 权重。两个方向都需有重叠
    tile_boundary_probability=.25, cell_px=8, hops=[1,2,4,8,16,32,1],
    graph_strength=2.,                     # 0 禁用跨窗图求解
    cell_min_valid=.5, target_coverage=.95, edge_gap_m=.10, edge_positive_weight=4.,
    region_jump_m=.15, region_min_side_px=64, region_min_overlap_px=16,
    depth_l1_weight=1., depth_edge_weight=.10,
    w_region=.20, overlap_loss_weight=.10, w_scene=.20, w_boundary=.05,
    # 可选物理接口。关闭时不读取 My_code_11、清晰图或散斑权重
    w_physics=0., physics_every=4, physics_rois=2, physics_roi_hw=[128,128],
    basis_root=str(ROOT.parent/'My_code_11'/'psf_global_basis'),
    basis_checkpoint='', clean_dir='',     # 仿真时的 Global Basis 权重与同名清晰图
    clean_mode='source',                   # source 原始 RGB 或灰度 / aligned 已对齐线性浮点灰度
    clean_resize_hw=None, clean_intensity_encoding='auto', clean_black_dn=0., clean_white_dn=None,
    physics_block_hw=[1,1], physics_tile_pixels=4096, physics_texture_min=.005,
    physics_check_mae=.001, physics_probe_m=.1, physics_check_frames=3,
    # 输入与几何。物理训练用原生 float32 线性测量，不要用相机 DN 版本
    depth_min=.6, depth_max=9., depth_scale=1., sensor_hw=None,
    center_crop_hw=None, sim_origin_xy=None, real_origin_xy=None,
    expected_hw=None, resize_before_inference_crop=False,
    input_encoding='linear', gain=1., black_level=0., white_level=None,
    sim_camera_profile='', real_camera_profile='', real_black_dn=None,
    real_dn_per_unit=None, real_white_dn=65504., repair_hot_pixels=True, allow_legacy_uint16=False,
    train_image_extensions=['.tif','.tiff'], val_image_extensions=['.tif','.tiff'],
    depth_extensions=['.tif','.tiff'], real_image_extensions=['.tif','.tiff','.png'],
    epochs=20, lr_head=3e-4, lr_encoder=1e-6, lr_decoder=5e-6,
    weight_decay=1e-4, grad_clip=1., lr_factor=.5, patience=3, min_lr_ratio=.02, seed=41,
    train_save_every=200,                  # 每轮第 1 步及每 N 步保存当前帧整图 PNG，0 关闭
    save_every=1,                          # 每 N 轮和末轮保存全部仿真测试图
    real_every=0,                          # 1 每轮实拍，0 关闭，其他正整数指定间隔
    fast_reconstruction_export=True,       # 全分辨率 PNG 快速无损压缩
    preview_width=640, error_max_m=1.,
    seam_band_px=12, seam_flat_m=.02, plots=True, save_depth_tiff=True,
)

VERSION = 'tiles-gray-joint-v1'
MODEL_KEYS = ('tile_hw','overlap_hw','cell_px','hops','graph_strength','cell_min_valid','depth_min','depth_max')


def _validate(c):
    if c['mode'] not in ('train','sim','real','both','physics_check'):
        raise ValueError('mode must be train / sim / real / both / physics_check')
    if c['layout'] not in ('pair','quad'):
        raise ValueError('layout must be pair or quad')
    if c['resume'] and (c['mode']!='train' or not c['joint_checkpoint']):
        raise ValueError('resume requires mode=train and joint_checkpoint')
    if c['mode'] in ('sim','real','both') and not c['joint_checkpoint']:
        raise ValueError('Set joint_checkpoint to the trained tiles_region_joint best.pt')
    if c['precision'] not in ('float32','float16','bfloat16'):
        raise ValueError('precision must be float32, float16 or bfloat16')
    if not 0<c['depth_min']<c['depth_max']<np.inf:
        raise ValueError('Require 0 < depth_min < depth_max in metres')
    if c.get('expected_hw') is not None or c.get('resize_before_inference_crop'):
        raise ValueError('Preserve native pitch with expected_hw=None and resize_before_inference_crop=False')
    if not c['hops'] or any(type(i) is not int or i<1 for i in c['hops']):
        raise ValueError('hops must contain positive grid distances')
    for k in ('tile_micro_batch','inference_batch_size','train_batches_per_frame','cell_px','epochs',
              'physics_every','physics_check_frames','seed','save_every','train_save_every','real_every','patience'):
        if type(c[k]) is not int or c[k] < (0 if k in ('train_save_every','real_every','patience','seed') else 1):
            raise ValueError(f'Invalid {k}={c[k]!r}')
    for k in ('depth_l1_weight','depth_edge_weight','w_region','overlap_loss_weight','w_scene',
              'w_boundary','w_physics','graph_strength','weight_decay'):
        if not 0<=c[k]<np.inf:
            raise ValueError(f'{k} must be nonnegative and finite')
    for k in ('lr_head','lr_encoder','lr_decoder','edge_gap_m','edge_positive_weight','grad_clip'):
        if not 0<c[k]<np.inf:
            raise ValueError(f'{k} must be positive and finite')
    if not 0<c['lr_factor']<1 or not 0<c['min_lr_ratio']<=1:
        raise ValueError('Require 0<lr_factor<1 and 0<min_lr_ratio<=1')
    if not 0<c['target_coverage']<=1 or not 0<c['cell_min_valid']<=1:
        raise ValueError('target_coverage and cell_min_valid must be in (0,1]')
    regions.validate(c)


def _json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf-8')


def _log(path,record):
    with path.open('a',encoding='utf-8') as file:
        file.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')


def _save(path,ck):
    tmp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        torch.save(ck,tmp)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _model(c,device,out):
    state = None
    if c['joint_checkpoint']:
        path = Path(c['joint_checkpoint']).expanduser()
        state = torch.load(path,weights_only=True,map_location='cpu')
        if state.get('version') != VERSION:
            raise ValueError('joint_checkpoint must come from tiles_region_joint. Use tiles_checkpoint for original Tiles.')
        arch = state['tiles_config']
        geometry = state['settings']
        tiles = DepthModel(arch,load_pretrained=False)
        print('[init] Full joint checkpoint selected. Original tiles_checkpoint is unused.')
    else:
        path = Path(c['tiles_checkpoint']).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'tiles_checkpoint={path}: provide an original full Tiles DA checkpoint')
        tiles,arch = load_checkpoint(path,'cpu',strict=True,report_path=out/'tiles_weight_load.json')
        geometry = arch
    if not tiled(arch) or tiles.backend!='da':
        raise ValueError('Require spatial_mode=tiles and depth_backend=da')
    for key in ('tile_hw','overlap_hw'):
        c[key] = list(c[key] if c[key] is not None else geometry[key])
    tile_plan(c['tile_hw'],c)
    if min(c['overlap_hw'])<1:
        raise ValueError('Both overlap_hw dimensions must be positive for the window graph')
    if state:
        different = [k for k in MODEL_KEYS if c[k]!=geometry[k]]
        if different:
            raise ValueError(f'Joint checkpoint differs from current settings for {different}; see settings.json')
        if c['resume'] and state['train_tiles']!=c['train_tiles']:
            raise ValueError('resume requires the original train_tiles optimizer groups; use resume=False to fine-tune')
    net = GrayTiles(tiles,c)
    if state:
        report = load_matching_tensors(net,state.pop('joint'),strict=True,source=str(path))
        _json(out/'joint_weight_load.json',report)
    total = sum(p.numel() for p in net.parameters())
    active = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"[joint] trainable {active:,}/{total:,} | mode={c['train_tiles']} | "
          f"tiles={c['tile_hw']} overlap={c['overlap_hw']} | {device}",flush=True)
    return net.to(device),arch,state


def _optimizer(net,c):
    buckets = dict(head=[],decoder=[],encoder=[])
    for name,p in net.named_parameters():
        if p.requires_grad:
            group = 'encoder' if name.startswith(('tiles.da.pretrained.','tiles.coord_embed.')) else (
                'decoder' if name.startswith('tiles.') else 'head')
            buckets[group].append(p)
    groups = [dict(params=v,name=k,lr=c['lr_'+k]) for k,v in buckets.items() if v]
    opt = torch.optim.AdamW(groups,weight_decay=c['weight_decay'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,mode='min',factor=c['lr_factor'],patience=c['patience'],
        min_lr=[g['lr']*c['min_lr_ratio'] for g in groups])
    scaler = torch.amp.GradScaler('cuda',enabled=c['precision']=='float16')
    return opt,sched,scaler


def _inputs(frame,device):
    return tuple(torch.as_tensor(frame[k],device=device) for k in ('y','measurement_valid'))


def _clear(c,op,frame,path):
    op.validate_optics(clean.optical_tags(path))
    return clean.load_clean(c,path,frame)


def _physics_check(op,c,pairs,device,out):
    """Validate source geometry and depth sensitivity before training, with no DA network."""
    rows = []
    for i,pair in enumerate(pairs[:c['physics_check_frames']]):
        f = read_input(c,'sim',pair)
        x = _clear(c,op,f,pair[0])
        inputs = [torch.as_tensor(a,device=device)[None] for a in (x,f['y'],f['gt'],f['valid'])]
        op.probe = c['physics_probe_m']
        _,stats = op(inputs[2],*inputs,[f['origin_yx']],f['sensor_hw'],random.Random(c['seed']+i))
        rows.append(dict(name=f['name'],**stats))
        print('[physics check]',rows[-1],flush=True)
    _json(out/'physics_check.json',rows)
    if not any(row['rois'] for row in rows):
        raise ValueError('No valid physical ROI. Check clean contrast, invalid depths, PSF halo and physics_roi_hw.')


def _update(net,f,starts,edges,c,device,opt,scaler,op,x,rng,inputs):
    y,observed,gt,valid = inputs
    origin,sensor = f['origin_yx'],f['sensor_hw']
    absolute = [(origin[0]+r,origin[1]+s) for r,s in starts]
    size = tile_plan(y.shape,c)['tile_hw']
    target,ok = boxes(gt,starts,size),boxes(valid,starts,size)
    opt.zero_grad(set_to_none=True)
    scene,out = net(y,observed,origin,sensor,starts,edges)
    pred = out['E']
    terms = loss_terms(pred,target,ok,c)
    scene_l1,boundary = supervision(scene,gt,valid,c)
    flat = [i for pair in edges for i in pair]
    positions = [absolute[i] for i in flat]
    zero = pred.flatten()[:0].sum()
    region = overlap = zero
    support = dict(regions=0,region_pairs=0,region_pixels=0)
    if flat:
        if c['overlap_loss_weight']:
            overlap = .5*(overlap_loss(pred[flat],ok[flat],positions)
                         +overlap_loss(out['C'][flat],ok[flat],positions))
        if c['w_region']:
            h,w = size
            def crop(key):
                return np.stack([f[key][r:r+h,s:s+w] for r,s in starts])[flat]
            region,support = regions.region_loss(pred[flat],crop('gt'),crop('valid'),positions,c)
    physical,stats = zero,dict(rois=0)
    if x is not None:
        clear = torch.as_tensor(np.stack([x[r:r+size[0],s:s+size[1]] for r,s in starts]),device=device)
        physical,stats = op(pred,clear,boxes(y,starts,size),target,ok,absolute,sensor,rng)
    total = (terms['loss'] + c['w_region']*region + c['overlap_loss_weight']*overlap
             + c['w_scene']*scene_l1 + c['w_boundary']*boundary + c['w_physics']*physical)
    if not torch.isfinite(total):
        raise FloatingPointError(f"{f['name']}: non-finite training objective")
    scaler.scale(total).backward()
    scaler.unscale_(opt)
    grad = torch.nn.utils.clip_grad_norm_(net.parameters(),c['grad_clip'],error_if_nonfinite=not scaler.is_enabled())
    scaler.step(opt)
    scaler.update()
    values = dict(loss=total,l1=terms['depth_l1'],gradient=terms['depth_edge'],overlap=overlap,
                  region=region,scene=scene_l1,boundary=boundary,physics=physical)
    losses = dict(zip(values,torch.stack(list(values.values())).detach().tolist()))
    return losses,dict(**support,windows=len(starts),edges=len(edges),grad_norm=float(grad)),stats


@torch.no_grad()
def _training_preview(net,c,folder,epoch,iteration,pair,f,inputs,starts):
    """Reconstruct the current frame after the update, never the sampled crop alone."""
    was_training = net.training
    try:
        net.eval()
        maps,_,plan,_ = predict(net,inputs[0],inputs[1],f['origin_yx'],f['sensor_hw'],final_only=True)
    finally:
        net.train(was_training)
    name = f"epoch{epoch:03d}_iter{iteration:06d}_{f['name']}"
    save_result(folder,name,f['y'],maps['E'],{},c,f['gt'],save_arrays=False)
    oy,ox = f['origin_yx']
    _log(folder/'previews.jsonl',dict(epoch=epoch,step=iteration,source=pair[0].name,
        preview=name+'.png',hw=list(f['y'].shape),supervised_fraction=float(f['valid'].mean()),
        window_origins_yx=[[oy+y,ox+x] for y,x in starts],grid_hw=plan['grid_hw']))


@torch.no_grad()
def _evaluate(net,c,device,pairs,split,folder,save,*,test_folder=None):
    net.eval()
    meter = Evaluation(folder,c,split)
    reports = []
    for n,pair in enumerate(pairs,1):
        f = read_input(c,split,pair)
        print(f"[{split} {n}/{len(pairs)}] {f['name']} {f['y'].shape}",flush=True)
        maps,edge,plan,report = predict(net,*_inputs(f,device),f['origin_yx'],f['sensor_hw'])
        meter.add(f,maps,plan,edge,save=save)
        if save and test_folder is not None:
            save_result(test_folder,f"{n-1:04d}_{f['name']}",f['y'],maps['E'],{},c,
                        f['gt'],save_arrays=False)
        reports.append(dict(file=pair[0].name,**report))
        del maps,edge,f
    _json(folder/'tile_consistency.json',dict(per_image=reports))
    result = meter.finish()
    metric = 'mae_m' if split=='sim' else 'seam_excess_m'
    print(f'[{split}] {metric}',{k:row[metric] for k,row in result.items()},flush=True)
    if split=='sim' and not result['E']['valid_pixels']:
        raise ValueError('No valid validation depth. Check depth_scale, depth_min/max and the selected ROI.')
    return result


def _train(net,arch,ck,c,device,train,val,real,op,out):
    opt,sched,scaler = _optimizer(net,c)
    first,step,best = 1,0,float('inf')
    if c['resume']:
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        if bool(ck['scaler'])!=scaler.is_enabled():
            raise ValueError('A float16 resume must use the original precision. For warm start use resume=False.')
        scaler.load_state_dict(ck['scaler'])
        first,step,best = ck['epoch']+1,ck['step'],ck['best_mae_m']
        if c['epochs'] < first:
            raise ValueError(f"epochs is the total target, must be at least {first} for this resume")
    for epoch in range(first,c['epochs']+1):
        start = time.perf_counter()
        net.train()
        order = list(range(len(train)))
        random.Random(c['seed']+epoch).shuffle(order)
        rows,skipped = [],[]
        previews,preview_seconds = 0,0.
        interval = c['train_save_every']
        counts = dict(windows=0,edges=0,regions=0,region_pairs=0,region_pixels=0)
        rois = attempts = successful = 0
        print(f"[epoch {epoch}/{c['epochs']}] {len(order)} frames | layout={c['layout']}",flush=True)
        for position,index in enumerate(order,1):
            pair = train[index]
            f = read_input(c,'sim',pair)
            if not f['valid'].any():
                skipped.append(f['name'])
                continue
            inputs = (*_inputs(f,device),torch.as_tensor(f['gt'],device=device),
                      torch.as_tensor(f['valid'],device=device))
            clear_frame = None
            for starts,edges in training_groups(f['valid'],c,epoch,index):
                active = op is not None and step%c['physics_every']==0
                if active and clear_frame is None:
                    clear_frame = _clear(c,op,f,pair[0])
                row,support,stats = _update(net,f,starts,edges,c,device,opt,scaler,op,
                                             clear_frame if active else None,
                                             random.Random(c['seed']+step),inputs)
                step += 1
                rows.append(row)
                for key in counts:
                    counts[key] += support[key]
                if active:
                    attempts += 1
                    rois += stats['rois']
                    successful += int(stats['rois']>0)
                    _log(out/'physics.jsonl',dict(epoch=epoch,iteration=len(rows),frame=f['name'],**stats))
                    if 'probe_plus_mae' in stats:
                        print('\n[physics]',stats,flush=True)
                phys_msg = (f"{row['physics']:.6g} ({stats['rois']} ROI)" if active else 'off/skip')
                print(f"\r[{epoch}:{len(rows)}] loss={row['loss']:.5f} l1={row['l1']:.4f} "
                      f"grad={row['gradient']:.4f} overlap={row['overlap']:.4f} "
                      f"region={row['region']:.4f} ({support['regions']}) "
                      f"scene={row['scene']:.4f} edge={row['boundary']:.4f} "
                      f"physics={phys_msg} | {position}/{len(order)}       ",end='',flush=True)
                if interval and (len(rows)==1 or len(rows)%interval==0):
                    t0 = time.perf_counter()
                    print(' [整幅训练预览]',end='',flush=True)
                    _training_preview(net,c,out/'train'/f'epoch{epoch:03d}',epoch,len(rows),
                                      pair,f,inputs,starts)
                    previews += 1
                    preview_seconds += time.perf_counter()-t0
            del inputs,clear_frame,f
        if not rows:
            raise ValueError('Training split has no valid supervised pixels.')
        seconds = time.perf_counter()-start-preview_seconds
        print(f"\n[train] {seconds:.1f} s | {previews} previews {preview_seconds:.1f} s | "
              f"{counts['region_pairs']}/{counts['edges']} pairs "
              f"with surfaces | {rois} physics ROIs in {attempts} attempts",flush=True)
        if not counts['regions'] and c['w_region']:
            print('[warning] No eligible surfaces. Check ROI, window layout, GT and region_* thresholds.')
        if attempts and not rois:
            print('[warning] No physics ROI used. Run physics_check and inspect valid pixels and texture.')
        folder = out/f'epoch_{epoch:03d}'
        save = epoch%c['save_every']==0 or epoch==c['epochs']
        metrics = _evaluate(net,c,device,val,'sim',folder/'sim',save,
                            test_folder=out/'test'/f'epoch{epoch:03d}')
        mae = float(metrics['E']['mae_m'])
        lr = {g['name']:g['lr'] for g in opt.param_groups}
        sched.step(mae)
        state = dict(version=VERSION,epoch=epoch,step=step,train_tiles=c['train_tiles'],
                     settings={k:c[k] for k in MODEL_KEYS},tiles_config=arch,joint=net.state_dict(),
                     optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),
                     best_mae_m=min(best,mae))
        _save(out/f'epoch_{epoch:03d}.pt',state)
        if mae < best:
            best = mae
            _save(out/'best.pt',state)
        _log(out/'history.jsonl',dict(epoch=epoch,updates=len(rows),skipped=skipped,
             train_seconds=seconds,preview_frames=previews,preview_seconds=preview_seconds,
             train={k:float(np.mean([r[k] for r in rows])) for k in rows[0]},
             **counts,physics_rois=rois,physics_attempts=attempts,physics_successful=successful,
             lr=lr,lr_after={g['name']:g['lr'] for g in opt.param_groups},
             val_mae_m=mae,val_3pct=metrics['E']['accuracy_3pct']))
        if real and epoch%c['real_every']==0:
            _evaluate(net,c,device,real,'real',folder/'real',True)


def run(settings=None):
    c = {**BASE,**SETTINGS,**(settings or {})}
    _validate(c)
    mode = c['mode']
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if c['device']=='auto' else c['device'])
    if device.type=='cpu':
        torch.set_num_threads(min(4,torch.get_num_threads()))
        if c['precision']!='float32':
            raise ValueError('Use precision=float32 on CPU')
    elif device.type!='cuda' or not torch.cuda.is_available():
        raise ValueError(f'{device} unavailable. Choose CPU or available CUDA.')
    elif c['precision']=='bfloat16' and not torch.cuda.is_bf16_supported():
        raise ValueError('bfloat16 is not supported by this CUDA device')
    torch.manual_seed(c['seed'])
    train = val = real = []
    if mode in ('train','physics_check'):
        train = list_frames(c if mode=='train' else dict(c,val_y=None,val_depth=None),'train')
        if not train:
            raise ValueError('No training pairs in train_y and train_depth.')
    if mode in ('train','sim','both'):
        val = list_frames(c if mode=='train' else dict(c,train_y=None,train_depth=None),'val')
        if not val:
            raise ValueError('No validation pairs in val_y and val_depth.')
    if mode in ('real','both') or (mode=='train' and c['real_every']):
        real = list_frames(c,'real')
        if not real:
            raise ValueError('No camera input in real_dir. Check real_image_extensions.')
    out = Path(c['output']).expanduser()/datetime.now().strftime('tiles_joint_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    print('[output]',out,flush=True)
    op = None
    if mode=='physics_check' or (mode=='train' and c['w_physics']>0):
        op = physics.PhysicsLoss(c,device)
        if c['sensor_hw'] is None:
            c['sensor_hw'] = list(op.sensor)
        elif tuple(c['sensor_hw'])!=op.sensor:
            raise ValueError(f"sensor_hw={c['sensor_hw']} differs from Global Basis {op.sensor}")
        print(f'[physics] kernel={op.ck["kernel_hw"]} | source={op.source_hw} | '
              f'core={op.roi} | block={op.block}',flush=True)
    if mode=='physics_check':
        _json(out/'settings.json',{k:c[k] for k in SETTINGS})
        _physics_check(op,c,train,device,out)
    else:
        net,arch,ck = _model(c,device,out)
        _json(out/'settings.json',{k:c[k] for k in SETTINGS})
        if mode=='train':
            _train(net,arch,ck,c,device,train,val,real,op,out)
        else:
            if val:
                _evaluate(net,c,device,val,'sim',out/'sim',True)
            if real:
                _evaluate(net,c,device,real,'real',out/'real',True)
    print('[done]',out,flush=True)
    return out


if __name__=='__main__':
    run()
