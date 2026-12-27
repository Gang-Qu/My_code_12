"""第二阶段。编辑本文件 SETTINGS 后直接运行。保持 My_code_12 和 My_code_11 的目录结构。"""
import csv
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
from PIL import Image
import torch

from frames import list_frames, read_frame
from calibrated import OpticalProbe
from overview import Overview
from fusion import SceneFusion, objective, resize
from settings import SETTINGS as PARENT
from metrics import EpochStats, make_amp
from outputs import save_result, write_depth_report, preview

HERE = Path(__file__).resolve().parent
SETTINGS = dict(
    mode='train',                      # train / eval / real
    basis_dir='',                      # 两个仓库并排放置时留空，否则填 My_code_11/psf_global_basis 绝对路径
    checkpoint=r'D:\calibration\global_basis_runs\best.pt',
    probe_checkpoint=r'D:\calibration\optical_stage1\probe.pt',
    da_checkpoint=r'D:\reconstruction\da\best.pt',  # My_code_12 训练权重；留空才用下面官方米制权重
    da_weights=r'D:\weights\depth_anything_v2_metric_hypersim_vits.pth',
    encoder='vits', metric_max_depth=20., global_max_side=672,
    fusion_checkpoint='',             # eval、real 必填；train 可选仅加载融合网络参数
    train_y=r'D:\dataset\train\linear', train_depth=r'D:\dataset\train\depth_gt',
    val_y=r'D:\dataset\val\linear', val_depth=r'D:\dataset\val\depth_gt',
    real_dir=r'D:\dataset\real', real_each_epoch=False,
    output=str(HERE/'runs'), cache_dir=str(HERE/'cache'), cache_optical=True,
    depth_min=.6, depth_max=9., depth_scale=1.,  # GT 数值乘 depth_scale 后为米
    center_crop_hw=None,              # 所有模式同一裁剪策略，禁止改变像素间距
    expected_hw=None, sensor_hw=None,  # 保留原像素间距，传感器尺寸由 Global Basis 权重提供
    input_encoding='linear', black_level=0., white_level=None, gain=1., repair_hot_pixels=True,
    train_image_extensions=['.tif', '.tiff'], depth_extensions=['.tif', '.tiff'],
    val_image_extensions=['.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp'],
    real_image_extensions=['.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp'],
    sim_origin_xy=None, real_origin_xy=None,  # 输入文件在传感器中的一基 (x,y)，全幅或有标签时留空
    sim_camera_profile='', real_camera_profile='',
    real_black_dn=None, real_dn_per_unit=None, real_white_dn=65504.,
    allow_legacy_uint16=False,
    stride=64,                        # 光学窗口间隔，8 的倍数；窗口尺寸自动读 probe.pt
    query_batch=256, optical_batch=64, # 首次生成模板的查询批量，逐帧光学窗口批量
    texture_floor=.01, gate_tolerance_m=.20,
    depth_l1_weight=1., depth_edge_weight=.10, base_weight=.25, gate_weight=.10,
    epochs=15, lr=3e-4, plateau_patience=3, plateau_factor=.5,
    device='auto', amp=False, amp_dtype='bfloat16', seed=41,
    train_preview_every=1,            # 每 N 轮保存本轮首帧更新前的全图预览，0 禁用
    test_export_every=1, test_save_npz=False, export_diagnostics=True,
    depth_report_every=5,             # 分箱图和 CSV 的轮次间隔，最后一轮也保存
)


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                               default=str), encoding='utf-8')


def _save(obj, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.'+uuid4().hex+'.tmp')
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _check(c):
    if c['mode'] not in ('train','eval','real'):
        raise ValueError("mode must be 'train', 'eval' or 'real'")
    if c['mode'] != 'train' and not c['fusion_checkpoint']:
        raise ValueError("For eval or real set fusion_checkpoint to a stage2 best.pt or epoch_XXXX.pt")
    for k in ('epochs','test_export_every','depth_report_every','train_preview_every','plateau_patience'):
        if type(c[k]) is not int or c[k] < (0 if k in ('train_preview_every','plateau_patience') else 1):
            raise ValueError(f'Invalid {k}={c[k]}')
    for k in ('lr', 'depth_l1_weight', 'gate_tolerance_m', 'texture_floor'):
        if not 0 < c[k] < np.inf:
            raise ValueError(f'{k} must be finite and positive')
    for k in ('depth_edge_weight','base_weight','gate_weight'):
        if not 0 <= c[k] < np.inf:
            raise ValueError(f'{k} must be finite and nonnegative')
    if not 0 < c['plateau_factor'] < 1:
        raise ValueError('plateau_factor must be between 0 and 1')


def _optical(c, probe, y, frame):
    args = y, frame['origin_yx'], frame['sensor_hw']
    if not c['cache_optical']:
        return probe.extract(*args)
    # Hash the actual linear signal (after ROI and camera calibration), never the labels.
    digest = sha256(json.dumps([probe.signature, frame['origin_yx'], frame['sensor_hw'],
                                list(y.shape)], sort_keys=True).encode())
    digest.update(memoryview(frame['y']).cast('B'))
    key = digest.hexdigest()
    path = Path(c['cache_dir']).expanduser()/'scores'/key[:2]/(key+'.pt')
    if path.is_file():
        item = torch.load(path, map_location='cpu', weights_only=True)
        scores = item['scores']
        hw = tuple((n+probe.stride-1)//probe.stride for n in y.shape[-2:])
        if (item['digest'] != key or scores.shape != (1, len(probe.depths_m)+2, *hw)
                or scores.dtype != torch.float32 or not torch.isfinite(scores).all()):
            raise ValueError(f'Invalid cached scores at {path}. Remove this file to regenerate.')
        return scores.to(y.device)
    scores = probe.extract(*args)
    _save(dict(digest=key, scores=scores.detach().contiguous().cpu()), path)
    return scores


class Pipeline:
    def __init__(self, c, device):
        self.c, self.device = c, device
        self.probe = OpticalProbe(c, device)
        c['stage2_field_sha256'] = self.probe.signature['field_sha256']
        self.overview = Overview(c, device)
        z = self.probe.depths_m
        if z[0] > c['depth_min']+.001 or z[-1] < c['depth_max']-.001 or np.diff(z).max() > .101:
            print('[warning] sparse/incomplete probe depths. For full-range comparisons use '
                  'optical_stage1 depth_mode="full" and its new probe.pt.', flush=True)
        self.net = SceneFusion(c, self.overview.feature_channels, z, self.probe.patch_size).to(device)
        self.identity = dict(version=1, optical=self.probe.signature, da=self.overview.signature,
                             depths_m=z, depth_range=[c['depth_min'], c['depth_max']],
                             texture_floor=c['texture_floor'])
        self.loaded_epoch = 0
        total = sum(v.numel() for v in self.net.parameters())
        if c['fusion_checkpoint']:
            ck = torch.load(Path(c['fusion_checkpoint']).expanduser(), map_location='cpu', weights_only=True)
            for key, ref in self.identity.items():
                if ck.get('identity', {}).get(key) != ref:
                    raise ValueError(f'fusion_checkpoint mismatch in {key}. Expected {ref}, '
                                     f"received {ck.get('identity', {}).get(key)}. Check original settings.json.")
            self.net.load_state_dict(ck['fusion'], strict=True)
            self.loaded_epoch = int(ck['epoch'])
            count = sum(ck['fusion'][k].numel() for k,_ in self.net.named_parameters())
            print(f'[fusion] loaded {count:,}/{total:,} parameters (numel, strict), epoch {self.loaded_epoch}')
        else:
            print(f'[fusion] new trainable decoder: {total:,} parameters')
        self.amp, self.dtype, self.scaler = make_amp(c, device)
        print(f'[stage2] {device} | sensor {self.probe.sensor_hw} | PSF window {self.probe.patch_size}, '
              f"stride {c['stride']}, {len(z)} candidates | frozen DA + PSF", flush=True)

    def predict(self, frame):
        y = torch.from_numpy(frame['y']).to(self.device, dtype=torch.float32)[None,None]
        measured = torch.from_numpy(frame['measurement_valid']).to(self.device)[None,None]
        optical = _optical(self.c, self.probe, y, frame)
        da, features = self.overview(y, frame['origin_yx'], frame['sensor_hw'], return_features=True)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.amp):
            result = self.net(y, measured, da, features, optical)
        result['da'] = da
        return result

    def target(self, frame):
        return tuple(torch.from_numpy(frame[key]).to(self.device)[None,None] for key in ('gt','valid'))


def _plane(x):
    return x[0,0].detach().float().cpu().numpy()


def _export(folder, f, pred, res, c):
    geo = dict(sensor_origin_yx=f['origin_yx'], sensor_hw=f['sensor_hw'], hw=list(pred.shape),
               tile_plan=None, method='optical_stage2', optical_stride=c['stride'])
    save_result(folder, f['name'], f['y'], pred, geo, c, gt=f['gt'],
                measurement_valid=f['measurement_valid'], save_npz=c['test_save_npz'])
    if c['export_diagnostics']:
        diag = folder/'diagnostics'
        diag.mkdir(parents=True, exist_ok=True)
        for key in ('optical_weight', 'gate', 'local_m', 'da', 'base'):
            plane = _plane(res[key])
            if key in ('da', 'base', 'local_m'):
                plane = (plane-c['depth_min'])/(c['depth_max']-c['depth_min'])
            Image.fromarray((np.clip(plane,0,1)*255).round().astype('uint8')).save(diag/f"{f['name']}_{key}.png")


@torch.no_grad()
def evaluate(pipe, split, pairs, folder, epoch, export=True, report=True):
    c = pipe.c
    pipe.net.eval()
    folder.mkdir(parents=True, exist_ok=True)
    meters = {key: EpochStats(c) for key in ('fusion','without_optics','da')}
    by_frame, diagnostics = [], []
    for i, pair in enumerate(pairs, 1):
        f = read_frame(c, split, pair, pipe.probe.sensor_hw)
        res = pipe.predict(f)
        pred = _plane(res['depth'])
        if not np.isfinite(pred).all():
            raise FloatingPointError(f"Nonfinite prediction for {pair[0]}")
        diagnostics.append(dict(frame=f['name'], origin_yx=f['origin_yx'], hw=list(pred.shape),
                                linear_mean=float(f['y'].mean(dtype=np.float64)),
                                linear_ge_one_fraction=float(np.mean(f['y'] >= 1)),
                                valid_measurement_fraction=float(f['measurement_valid'].mean()),
                                mean_gate=float(res['gate'].mean()),
                                mean_optical_weight=float(res['optical_weight'].mean()),
                                mean_shift_from_base_m=float((res['depth']-res['base']).abs().mean())))
        if export:
            _export(folder, f, pred, res, c)
        if split != 'real':
            for name, value in (('fusion',pred), ('without_optics',_plane(res['base'])),
                                ('da',_plane(resize(res['da'],pred.shape)))):
                stats = meters[name].update(value[None], f['gt'][None], f['valid'][None])
                by_frame.append(dict(frame=f['name'], model=name, **stats))
        print(f"\r[{split}] {i}/{len(pairs)} {f['name']}   ", end='\n' if i==len(pairs) else '', flush=True)
        del res, f, pred
    _json(folder/'input_and_gate.json', diagnostics)
    if split == 'real':
        return
    result = {k: m.result() for k,m in meters.items()}
    if not result['fusion']['valid_pixels']:
        raise ValueError('No valid evaluation pixels. Check depth_scale, depth_min/max and measurement units.')
    _json(folder/'comparison.json', result)
    _json(folder/'per_frame.json', by_frame)
    main = dict(**result['fusion'], epoch=epoch, evaluation=dict(split=split, bin_width_m=.1))
    if report:
        write_depth_report(folder, main)
    else:
        _json(folder/'metrics.json', main)
    print('[val] MAE (m) ' + ' | '.join(f"{k} {v['mae_m']:.4f}" for k,v in result.items()) +
          f" | fusion delta1 {main['delta1']:.3%}  3% {main['accuracy_3pct']:.3%}", flush=True)
    return result


def train_epoch(pipe, pairs, run_dir, epoch, optimizer):
    c, net = pipe.c, pipe.net
    net.train()
    preview_step = c['train_preview_every']
    sums, used, skipped = {}, 0, 0
    start = time.perf_counter()
    for step, index in enumerate(np.random.default_rng(c['seed']+epoch).permutation(len(pairs)), 1):
        frame = read_frame(c, 'train', pairs[index], pipe.probe.sensor_hw)
        if not frame['valid'].any():
            skipped += 1
            continue
        optimizer.zero_grad(set_to_none=True)
        res = pipe.predict(frame)
        terms = objective(net, res, *pipe.target(frame), c)
        if not torch.isfinite(terms['loss']):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}, frame {frame['name']}")
        pipe.scaler.scale(terms['loss']).backward()
        pipe.scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=not pipe.scaler.is_enabled())
        pipe.scaler.step(optimizer)
        pipe.scaler.update()
        if used == 0 and preview_step and epoch % preview_step == 0:
            preview(run_dir/f'train_epoch_{epoch:04d}.png', frame['y'], _plane(res['depth']), c,
                    frame['gt'], full_resolution=True)
        used += 1
        vals = torch.stack([v.detach() for v in terms.values()]).tolist()
        for k,v in zip(terms, vals):
            sums[k] = sums.get(k, 0.) + v
        print(f"\r[epoch {epoch}/{c['epochs']}] " + '  '.join(f'{k} {v:.4f}' for k,v in zip(terms, vals))
              + f'  {step}/{len(pairs)}  ', end='', flush=True)
        del terms, res, frame
    if not used:
        raise ValueError('No usable training frames. Check input folders, sensor calibration and depth units.')
    elapsed = time.perf_counter()-start
    print(f'\n[train] {used} frames, {skipped} skipped, {elapsed:.1f}s', flush=True)
    return dict(**{k: v/used for k,v in sums.items()}, used=used, skipped=skipped, seconds=elapsed)


def run(settings=None):
    c = {**PARENT, **SETTINGS, **(settings or {})}
    _check(c)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if c['device']=='auto' else c['device'])
    if device.type not in ('cpu','cuda') or (device.type=='cuda' and not torch.cuda.is_available()):
        raise ValueError(f'device={device} unavailable, select cpu or a CUDA device')
    torch.manual_seed(c['seed'])
    if device.type=='cpu':
        torch.set_num_threads(min(4,torch.get_num_threads()))
    train = c['mode']=='train'
    splits = ['train','val'] if train else ['val' if c['mode']=='eval' else 'real']
    if train and c['real_each_epoch']:
        splits.append('real')
    records = {key: list_frames(c,key) for key in splits}
    for key, pairs in records.items():
        if not pairs:
            raise ValueError(f'No {key} files matched. Check directories, suffixes and paired file names.')
    if train and {f.resolve() for p in records['train'] for f in p} & {f.resolve() for p in records['val'] for f in p}:
        raise ValueError('Same files used by train and validation')
    pipe = Pipeline(c, device)
    root = Path(c['output']).expanduser()/datetime.now().strftime('fusion_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    _json(root/'settings.json', dict(settings={k:c[k] for k in SETTINGS}, identity=pipe.identity))
    print(f"[output] {root}", flush=True)
    if not train:
        evaluate(pipe, splits[0], records[splits[0]], root/splits[0], pipe.loaded_epoch)
        return root
    optimizer = torch.optim.AdamW(pipe.net.parameters(), lr=c['lr'])
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=c['plateau_factor'], patience=c['plateau_patience'])
    best = float('inf')
    for epoch in range(1,c['epochs']+1):
        lr = optimizer.param_groups[0]['lr']
        stats = train_epoch(pipe, records['train'], root, epoch, optimizer)
        current = dict(identity=pipe.identity, epoch=epoch, fusion=pipe.net.state_dict())
        _save(current, root/f'epoch_{epoch:04d}.pt')
        export = epoch%c['test_export_every']==0 or epoch==c['epochs']
        report = epoch%c['depth_report_every']==0 or epoch==c['epochs']
        val = evaluate(pipe, 'val', records['val'], root/f'val_{epoch:04d}', epoch, export, report)
        mae = val['fusion']['mae_m']
        if mae < best:
            _save(current, root/'best.pt')
            best = mae
        schedule.step(mae)
        row = dict(epoch=epoch, lr=lr, **stats, val_mae_m=mae, val_delta1=val['fusion']['delta1'],
                   val_3pct=val['fusion']['accuracy_3pct'], without_optics_mae_m=val['without_optics']['mae_m'],
                   da_mae_m=val['da']['mae_m'])
        with (root/'history.csv').open('a', newline='', encoding='utf-8') as fp:
            writer = csv.DictWriter(fp, list(row))
            if epoch==1:
                writer.writeheader()
            writer.writerow(row)
        if c['real_each_epoch']:
            evaluate(pipe, 'real', records['real'], root/f'real_{epoch:04d}', epoch)
    return root


if __name__ == '__main__':
    run()
