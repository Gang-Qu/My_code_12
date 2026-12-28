"""无需训练。编辑下方 SETTINGS，直接运行本文件。"""
from datetime import datetime
from itertools import islice, product
from pathlib import Path
import json
from time import perf_counter

import numpy as np
import torch
import tifffile

if __package__:
    from .inputs import load_models, list_inputs, read_input, phase_inference
    from .guide import sample_patch, phase_fusion
    from .reports import Reporter
    from .panels import write_panels, zoom_rect
else:
    from inputs import load_models, list_inputs, read_input, phase_inference
    from guide import sample_patch, phase_fusion
    from reports import Reporter
    from panels import write_panels, zoom_rect

from settings import SETTINGS as DEFAULTS
import sampling
from tile_inference import tile_plan, _axis_weights
from global_depth import global_hw, area_reduce, fuse_depth
from tile_bias import TileBias
from tile_consistency import TileConsistency

SETTINGS = dict(
    mode='both',  # both / sim / real
    tiles_checkpoint=r'D:\reconstruction\tiles\best.pt',
    phase_checkpoint=r'D:\reconstruction\phase\best.pt',
    val_y=r'D:\dataset\val\linear',
    val_depth=r'D:\dataset\val\depth_gt',
    real_dir=r'D:\dataset\real',
    output=str(Path(__file__).resolve().parent/'runs'),
    device='auto', inference_precision='float32',
    inference_batch_size=1, phase_batch_size=1,
    depth_min=.6, depth_max=9., depth_scale=1.,  # GT 乘 depth_scale 得米
    sensor_hw=None,           # 未标注且已裁剪时填 [3672,5496] 等实际传感器尺寸
    sim_origin_xy=None, real_origin_xy=None,   # 文件左上角在传感器中的一基 (x,y)
    center_crop_hw=None,      # 两套网络共用原生像素 ROI。None 完整输入
    expected_hw=None, resize_before_inference_crop=False,
    sim_camera_profile='', real_camera_profile='',
    real_black_dn=None, real_dn_per_unit=None, real_white_dn=65504.,
    allow_legacy_uint16=False,  # 仅复现旧的无标定 uint16 除 65535 时打开
    input_encoding='linear', black_level=0., white_level=None, gain=1., repair_hot_pixels=True,
    val_image_extensions=['.tif','.tiff','.png','.jpg','.jpeg','.bmp'],
    real_image_extensions=['.tif','.tiff','.png','.jpg','.jpeg','.bmp'],
    depth_extensions=['.tif','.tiff'],
    tile_hw=None, overlap_hw=None,   # None 分别复用 Tiles 权重的窗口和重叠设置
    global_max_side=672, global_blend=.5, global_grid_hw=[2,3],   # 仅 B
    tile_bias_strength=1.,            # 仅 C，原版标量校正的应用强度
    tile_bias_limit_m=.5,             # C/D/E 每个偏差系数的绝对值上限
    phase_blur_px=9, phase_knots=8,   # D/E 引导图去噪核宽，每窗沿相对深度的控制点数
    fit_step_px=7, edge_sigma=.10,    # 采样步长建议与 Phase 网格边长互质，避免只取固定子图
    huber_m=.12, anchor_weight=.006, knot_smooth_weight=.002, solver_maxiter=300,
    order_weight=.04, order_span_px=48, order_min_phase=.15, phase_far_is_larger=True,
    preview_width=720, error_max_m=.5, zoom_hw=[400,600],
    zoom_origin_yx=None,   # None 自动选择靠近中心的接缝，或填最终 ROI 内零基 (y,x)
    seam_band_px=12, seam_flat_m=.02, plots=True,
    save_depth_tiff=False, # 设 True 额外保存 A–E 全分辨率 float32 深度，默认只保存对比图及统计
)


def _validate(c):
    if c['mode'] not in ('both','sim','real'):
        raise ValueError("mode must be 'both', 'sim' or 'real'")
    if not 0 < c['depth_min'] < c['depth_max'] < np.inf:
        raise ValueError('Set 0 < depth_min < depth_max in metres')
    for name in ('fit_step_px','phase_knots','phase_blur_px','solver_maxiter','order_span_px'):
        if type(c[name]) is not int or c[name] < 1:
            raise ValueError(f"{name}={c[name]!r} must be a positive integer")
    if c['phase_knots']<2 or c['phase_blur_px']%2==0:
        raise ValueError('Require phase_knots >= 2 and an odd phase_blur_px')
    for name in ('anchor_weight','edge_sigma','tile_bias_limit_m','huber_m','error_max_m'):
        if not 0 < c[name] < np.inf:
            raise ValueError(f'{name} must be positive and finite')
    for name in ('order_weight','knot_smooth_weight'):
        if not 0 <= c[name] < np.inf:
            raise ValueError(f'{name} must be nonnegative and finite')
    for name in ('global_blend','tile_bias_strength','order_min_phase'):
        if not 0 < c[name] <= 1:
            raise ValueError(f'{name} must be in (0,1] to run the five comparisons')
    if type(c['phase_far_is_larger']) is not bool:
        raise ValueError('phase_far_is_larger must be True or False')


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str),
                    encoding='utf-8')


@torch.no_grad()
def compare(net, cfg, frame, phase, device, c, *, verbose=True):
    """A, B, C use the exact existing window, bias and global correction implementations.
    Stream native predictions once. Only sampled local predictions survive for fitting D/E.
    """
    raw = torch.from_numpy(frame['y']).to(device=device, dtype=torch.float32)
    origin, sensor = frame['origin_yx'], frame['sensor_hw']
    if phase.shape != raw.shape:
        raise ValueError(f'Phase {phase.shape} and Tiles {raw.shape} must be co-registered')
    plan = tile_plan(raw.shape, cfg)
    ys, xs = plan['starts_y'], plan['starts_x']
    th, tw = plan['tile_hw']
    wy, wx = _axis_weights(ys,th,device), _axis_weights(xs,tw,device)
    bias, tracker = TileBias(plan,cfg), TileConsistency(plan)
    a, b = torch.zeros_like(raw), torch.zeros_like(raw)
    slices = product(range(len(ys)),range(len(xs)))
    sample_rows = []
    batch = cfg['inference_batch_size']
    precision = cfg['inference_precision']
    with torch.autocast(raw.device.type, enabled=precision!='float32', dtype=getattr(torch,precision)):
        overview = area_reduce(raw, global_hw(raw.shape,cfg['global_max_side']))
        coarse = net.forward_global(overview, raw.shape, origin, sensor)
        total = len(ys)*len(xs)
        while ids := list(islice(slices,batch)):
            rois = [np.s_[ys[i]:ys[i]+th,xs[j]:xs[j]+tw] for i,j in ids]
            starts = [(origin[0]+ys[i],origin[1]+xs[j]) for i,j in ids]
            windows = torch.stack([raw[roi] for roi in rois])
            tiles = net.forward_tiles(windows,starts,sensor)
            if tiles.shape != windows.shape:
                raise ValueError(f'forward_tiles returned {tiles.shape}, expected {windows.shape}')
            corrected = fuse_depth(tiles,coarse,raw.shape,origin,starts,cfg)
            for (i,j),roi,local,value in zip(ids,rois,tiles,corrected):
                tracker.update(i,j,local,value)
                bias.update(i,j,local)
                blend = wy[i][:,None]*wx[j][None,:]
                a[roi].addcmul_(local.float(),blend)
                b[roi].addcmul_(value.float(),blend)
                step = c['fit_step_px']
                rr,cc,sub = sample_patch(local.float(),ys[i],xs[j],step)
                sample_rows.append((rr,cc,sub))
            if verbose:
                print(f"\r[tiles] {len(sample_rows)}/{total}",end='\n' if len(sample_rows)==total else '',flush=True)
    corrected_c = a.clone()
    bias_report = bias.apply(corrected_c,wy,wx)
    results = dict(A=a.cpu().numpy(), B=b.cpu().numpy(), C=corrected_c.cpu().numpy())
    if not all(np.isfinite(z).all() for z in results.values()):
        raise FloatingPointError('Nonfinite tile predictions, check the model or inference precision.')
    if verbose:
        print('[guide] fitting boundary offsets and ordering',flush=True)
    # One host transfer for all sampled predictions. Avoid synchronising CUDA at every window.
    packed = torch.cat([v.reshape(-1) for _,_,v in sample_rows]).cpu().numpy()
    pos = 0
    samples = []
    for rr,cc,v in sample_rows:
        samples.append((rr,cc,packed[pos:pos+v.numel()].reshape(v.shape)))
        pos += v.numel()
    d,e,guide_report = phase_fusion(results['A'],results['C'],phase,frame['measurement_valid'],
                                   samples,plan,[v.cpu().numpy() for v in wy],
                                   [v.cpu().numpy() for v in wx],c)
    results.update(D=d,E=e)
    diag = dict(tile_plan=plan, overview_hw=list(coarse.shape), A_B_overlap=tracker.result(),
                C_bias=bias_report, phase_fit=guide_report)
    return results, diag


def _describe(net_cfg):
    keys = ('spatial_mode','depth_backend','encoder','use_coordinate_prior','use_refiner',
            'phase_grid_xy','phase_mask_mode','phase_mask_seed','phase_arch','tile_hw','overlap_hw',
            'global_max_side','global_blend','global_grid_hw','inference_batch_size','inference_precision')
    return {k:net_cfg.get(k) for k in keys}


def _score_line(stats, key):
    return '  '.join(f"{k}={v[key]:.4f}" if v[key] is not None else f'{k}=n/a' for k,v in stats.items())


def _run_split(c, models, device, folder, split):
    tile_net, tc, phase_net, pc = models
    paths = list_inputs(c,split)
    if not paths:
        raise ValueError(f'{split}: no matching inputs, check paths and file extensions')
    meter = Reporter(folder,c,split)
    for n,pair in enumerate(paths,1):
        t0 = perf_counter()
        f = read_input(c,split,pair)
        out = folder/'frames'/f['name']
        out.mkdir(parents=True,exist_ok=False)
        shape = f['y'].shape
        zoom_rect(shape,tile_plan(shape,tc),c)
        print(f"[{split} {n}/{len(paths)}] {f['name']} {shape} | phase",flush=True)
        # Never send ground truth or its validity mask to either model or the fusion solver.
        signals = {k:v for k,v in f.items() if k not in ('gt','valid')}
        phase = phase_inference(phase_net,pc,signals,device).cpu().numpy()
        t1 = perf_counter()
        predictions,diag = compare(tile_net,tc,signals,phase,device,c)
        if 'fallback' in diag['phase_fit']:
            print('[guide] '+diag['phase_fit']['fallback'],flush=True)
        else:
            stats = diag['phase_fit']
            status = f"reused D ({stats['E']['reason']})" if stats['E'].get('reused_D') else 'order fit'
            print(f"[guide] overlap samples={stats['overlap_samples']}, "
                  f"order pairs={stats['order_pairs']}, E={status}",flush=True)
            for arm in ('D','E'):
                if not diag['phase_fit'][arm]['converged']:
                    print(f"[guide] {arm} solver reached iteration limit. See diagnostics.json.",flush=True)
        t2 = perf_counter()
        plan = diag['tile_plan']
        scores = meter.add(f,predictions,plan)
        shown_phase = phase if c['phase_far_is_larger'] else -phase
        zoom = write_panels(out,f,predictions,shown_phase,plan,c,scores)
        if c['save_depth_tiff']:
            for key,z in predictions.items():
                tifffile.imwrite(out/f'{key}_depth_m.tiff',z.astype(np.float32,copy=False),
                                 metadata=dict(units='m',sensor_hw=f['sensor_hw'],
                                               origin_xy=[v+1 for v in reversed(f['origin_yx'])]))
        valid = f['measurement_valid']
        diag.update(name=f['name'], sensor_hw=f['sensor_hw'], origin_yx=f['origin_yx'],
                    zoom_yxhw=zoom, signal_mean=float(f['y'].mean(dtype=np.float64)),
                    ge_one_fraction=float(np.mean(f['y']>=1)), usable_fraction=float(valid.mean()),
                    seconds=dict(read_phase=t1-t0,tiles_and_fit=t2-t1,reports=perf_counter()-t2))
        _json(out/'diagnostics.json',diag)
        _json(out/'metrics.json',scores)
        field = 'mae_m' if split=='sim' else 'seam_excess_m'
        print(f'[{split}] {field} '+_score_line(scores,field),flush=True)
        del predictions,phase,shown_phase,signals,f
    pooled = meter.finish()
    if split == 'sim' and not pooled['A']['valid_pixels']:
        print('[warning] No supervised pixels. Check depth_min, depth_max, depth_scale and registration.')
    print(f'[{split} pooled] seam_excess_m '+_score_line(pooled,'seam_excess_m'),flush=True)
    if split=='sim':
        for key in ('mae_m','accuracy_3pct'):
            print('[sim pooled] '+key+' '+_score_line(pooled,key),flush=True)


def run(settings=None):
    c = {**DEFAULTS,**SETTINGS,**(settings or {})}
    _validate(c)
    chosen = ('cuda' if torch.cuda.is_available() else 'cpu') if c['device']=='auto' else c['device']
    device = torch.device(chosen)
    if device.type=='cpu':
        torch.set_num_threads(min(4,torch.get_num_threads()))
    elif device.type!='cuda' or not torch.cuda.is_available():
        raise ValueError(f'device={device} unavailable. Please select cpu or an available CUDA GPU.')
    folder = Path(c['output']).expanduser()/datetime.now().strftime('compare_%Y%m%d_%H%M%S_%f')
    folder.mkdir(exist_ok=False,parents=True)
    print(f'[output] {folder}',flush=True)
    models = load_models(c,device,folder)
    _json(folder/'settings.json',dict(settings={k:c[k] for k in SETTINGS}, device=str(device),
                                     tiles=_describe(models[1]),phase=_describe(models[3])))
    # Keep the legacy fixed-mask writer inside the experiment. The seed and
    # generation algorithm still come from the checkpoint and the parent repo.
    old_dir = sampling.MASK_DIR
    try:
        sampling.MASK_DIR = folder/'phase_masks'
        for split in (('sim','real') if c['mode']=='both' else (c['mode'],)):
            _run_split(c,models,device,folder/split,split)
    finally:
        sampling.MASK_DIR = old_dir
    print(f'[done] {folder}')
    return folder


if __name__ == '__main__':
    run()
