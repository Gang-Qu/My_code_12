"""Edit SETTINGS and run. All three calibrated images are derived from raw Phase."""
from datetime import datetime
import csv
from math import gcd
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import tifffile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
import sampling
from settings import SETTINGS as DEFAULTS
from phase_guided_tiles.inputs import load_models, list_inputs, read_input, phase_inference
from phase_guided_tiles.reports import Reporter
from phase_guided_tiles.run_compare import _describe, _json, _score_line
from tiles_calibrated_phase.calibration import calibrate, validate
from tiles_calibrated_phase.panels import write_panels, LABELS
from tiles_calibrated_phase.reference import raw_tiles


SETTINGS = dict(
    mode='both',                           # sim / real / both
    phase_checkpoint=r'D:\reconstruction\phase\best.pt',
    tiles_checkpoint=r'D:\reconstruction\tiles\best.pt',
    val_y=r'D:\dataset\val\linear',
    val_depth=r'D:\dataset\val\depth_gt',
    real_dir=r'D:\dataset\real',
    output=str(Path(__file__).resolve().parent/'runs'),
    device='auto', inference_precision='float32',
    phase_batch_size=1, inference_batch_size=1,
    depth_min=.6, depth_max=9., depth_scale=1.,  # 仅评价范围和显示范围，GT 乘 depth_scale 得米
    sensor_hw=None, sim_origin_xy=None, real_origin_xy=None, # 传感器原点按一基 [x,y]
    center_crop_hw=None,                  # 两个模型共用原生像素，默认不裁剪
    real_camera_profile='', sim_camera_profile='',
    real_black_dn=None, real_dn_per_unit=None, real_white_dn=65504.,
    allow_legacy_uint16=False,            # 复现旧版无标签 uint16 除 65535 时设 True
    input_encoding='linear', black_level=0., white_level=None, gain=1., repair_hot_pixels=True,
    tile_hw=None, overlap_hw=None,        # None 沿用 Tiles 权重配置
    fit_step_px=7,                        # 校正参考点的采样间隔，输出保留全分辨率
    overlap_sigma_m=.25,                  # 重叠窗同点预测标准差达此值时参考权重减半
    edge_fraction=.08,                    # Phase 边界降权，按本帧深度跨度的比例计算
    huber_m=.20, fit_rounds=7,            # 鲁棒拟合阈值和迭代次数，不训练神经网络
    min_anchors=32, min_phase_span_m=.05, min_rank_corr=.15,
    gain_min=.08, gain_max=8.,            # C/D/E 映射斜率范围
    curve_knots=9, curve_prior=.02,       # D 向 C 收缩
    local_grid_hw=[3,4],                  # E 整个视场的平滑校正网格，与 Tiles 网格无关
    local_prior=.20, local_limit_m=.35,   # 向 D 收缩，E 相对 D 的最大改变量
    preview_width=720, error_max_m=.5, zoom_hw=[400,600], zoom_origin_yx=None,
    seam_band_px=12, seam_flat_m=.02, plots=True,
    save_depth_tiff=False,                # True 保存五组原分辨率 float32 米制深度
)


def _plot(path, info, phase, tiles, valid):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7,5), constrained_layout=True)
    ax = fig.subplots()
    s = info['fit_step_px']
    p,t = phase[::s,::s],tiles[::s,::s]
    use = np.flatnonzero(valid[::s,::s] & (p>0) & (t>0))
    if len(use)>6000:
        use = np.random.default_rng(71).choice(use,6000,replace=False)
    ax.scatter(p.ravel()[use],t.ravel()[use],s=4,c='#677a91',alpha=.20,label='Raw pairs')
    if 'fallback' in info:
        ax.set_title('Kept A: '+info['fallback'],fontsize=11)
    else:
        x = np.asarray(info['phase_knots_m'])
        z = np.asarray(info['local_curves_m']).reshape(-1,len(x))
        ax.fill_between(x,z.min(0),z.max(0),color='#a33e67',alpha=.22,label='E local range')
        ax.plot(x,x,'--',color='#676767',label='A unchanged')
        ax.plot(x,x*info['gain']+info['offset_m'],color='#744db5',label='C affine')
        ax.plot(x,info['global_curve_m'],'o-',color='#098e82',ms=4,label='D monotone')
        ax.set_title(f"Phase calibration   /   rank agreement {info['rank_corr']:.3f}")
    ax.set(xlabel='Raw Phase (m)',ylabel='Tiles reference or calibrated Phase (m)')
    ax.grid(alpha=.18)
    ax.legend(fontsize=9)
    fig.savefig(path,dpi=145)


def _frame(f,models,device,c,folder,meter):
    tiles_net,tc,phase_net,pc = models
    out = folder/'frames'/f['name']
    out.mkdir(exist_ok=False,parents=True)
    data = {k:f[k] for k in ('y','name','measurement_valid','origin_yx','sensor_hw')}
    t0=perf_counter()
    phase = phase_inference(phase_net,pc,data,device).cpu().numpy()
    t1=perf_counter()
    tiles,conf,plan,agreement = raw_tiles(tiles_net,tc,data,device,c)
    t2=perf_counter()
    valid = data['measurement_valid']
    images,fit = calibrate(phase,tiles,valid,conf,c)
    t3=perf_counter()
    if 'fallback' in fit:
        print('[kept Phase] '+fit['fallback'],flush=True)
    else:
        print(f"[calibration] anchors={fit['anchors']}, rank={fit['rank_corr']:.3f}, "
              f"gain={fit['gain']:.3f}, offset={fit['offset_m']:+.3f} m",flush=True)
    # Ground truth and its validity first enter here, after all outputs are complete.
    scores = meter.add(f,images,plan)
    rect = write_panels(out,f,images,plan,c,scores)
    if c['plots']:
        _plot(out/'calibration.png',fit,phase,tiles,valid)
    if c['save_depth_tiff']:
        for key,z in images.items():
            tifffile.imwrite(out/f'{key}_depth_m.tiff',z.astype(np.float32,copy=False),
                             metadata=dict(units='m',sensor_hw=f['sensor_hw'],
                                           origin_xy=[i+1 for i in reversed(f['origin_yx'])]))
    _json(out/'metrics.json',scores)
    diag = dict(name=f['name'],sensor_hw=f['sensor_hw'],origin_yx=f['origin_yx'],zoom_yxhw=rect,
                signal_mean=float(f['y'].mean(dtype=np.float64)),ge_one_fraction=float(np.mean(f['y']>=1)),
                usable_fraction=float(valid.mean()),tile_plan=plan,tile_agreement=agreement,
                calibration=fit,seconds=dict(phase=t1-t0,tiles=t2-t1,calibrate=t3-t2,reports=perf_counter()-t3))
    _json(out/'diagnostics.json',diag)
    return scores,dict(frame=f['name'],status=fit.get('fallback','calibrated'),
                       anchors=fit.get('anchors',0),rank_corr=fit.get('rank_corr'),
                       gain=fit.get('gain'),offset_m=fit.get('offset_m'),
                       nodes_using_global=fit.get('nodes_using_global'),
                       max_local_change_m=fit.get('max_local_change_m'),
                       overlap_std_mean_m=agreement['overlap_std_mean_m'])


def _split(c,models,device,folder,split):
    pairs = list_inputs(c,split)
    if not pairs:
        raise ValueError(f'{split}: no matching files. Check directory and filename extensions.')
    meter = Reporter(folder,c,split)
    fits = []
    for i,pair in enumerate(pairs,1):
        f = read_input(c,split,pair)
        print(f"[{split} {i}/{len(pairs)}] {f['name']} {f['y'].shape} | Phase base",flush=True)
        scores,fit = _frame(f,models,device,c,folder,meter)
        fits.append(fit)
        field = 'mae_m' if split=='sim' else 'seam_excess_m'
        print(f'[{split}] {field} '+_score_line(scores,field),flush=True)
        del f
    pooled = meter.finish()
    with (folder/'calibration_summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(fits[0]))
        writer.writeheader()
        writer.writerows(fits)
    count = sum(row['status']=='calibrated' for row in fits)
    print(f'[{split}] calibrated {count}/{len(fits)}, kept raw Phase {len(fits)-count}',flush=True)
    if split=='sim' and not pooled['A']['valid_pixels']:
        print('[warning] No valid GT. Check depth_scale, depth_min, depth_max and registration.')
    for key in (('mae_m','accuracy_3pct','seam_excess_m') if split=='sim' else ('seam_excess_m',)):
        print(f'[{split} pooled] {key} '+_score_line(pooled,key),flush=True)


def run(settings=None):
    c = {**DEFAULTS,**SETTINGS,**(settings or {})}
    if c['mode'] not in ('sim','real','both'):
        raise ValueError("mode must be 'sim', 'real' or 'both'")
    if not 0<c['depth_min']<c['depth_max']<np.inf:
        raise ValueError('Require 0 < depth_min < depth_max in metres')
    validate(c)
    name = ('cuda' if torch.cuda.is_available() else 'cpu') if c['device']=='auto' else c['device']
    device = torch.device(name)
    if device.type=='cpu':
        torch.set_num_threads(min(4,torch.get_num_threads()))
    elif device.type!='cuda' or not torch.cuda.is_available():
        raise ValueError(f'device={device} unavailable, use cpu or available CUDA')
    folder = Path(c['output']).expanduser()/datetime.now().strftime('calibrate_%Y%m%d_%H%M%S_%f')
    folder.mkdir(exist_ok=False,parents=True)
    print(f'[output] {folder}',flush=True)
    # Replay each trained architecture, never request a global or bias-corrected reference.
    c.update(tile_bias_strength=0.,use_global_depth=False,inference_global_depth=False)
    models = load_models(c,device,folder)
    pc = models[3]
    if pc.get('phase_mask_mode')=='regular' and any(gcd(c['fit_step_px'],n)>1 for n in pc.get('phase_grid_xy',[4,2])):
        print('[warning] fit_step_px and phase_grid_xy share factors. Use a coprime step to sample all phases.')
    _json(folder/'settings.json',dict(methods=LABELS,settings={k:c[k] for k in SETTINGS},
                                       device=str(device),tiles=_describe(models[1]),phase=_describe(pc)))
    old = sampling.MASK_DIR
    try:
        sampling.MASK_DIR = folder/'phase_masks'
        for split in (('sim','real') if c['mode']=='both' else (c['mode'],)):
            _split(c,models,device,folder/split,split)
    finally:
        sampling.MASK_DIR = old
    print(f'[done] {folder}')
    return folder


if __name__=='__main__':
    run()
