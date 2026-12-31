"""Edit SETTINGS, then run this file directly. No command-line parameters."""
from datetime import datetime
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from data import train_depth_threshold
from optical_stage2.frames import list_frames
from settings import SETTINGS as BASE
from tiles_global_reference.frames import read_frame
from tiles_region_joint.run_tiles import _json
from block_phase_da.engine import train
from block_phase_da.evaluation import evaluate
from block_phase_da.geometry import BlockPhase
from block_phase_da.reconstruction import decode_plan
from block_phase_da.weights import load_da


SETTINGS = dict(
    mode='sim',                # sim / real / both / train / check（只查输入和采样，无需权重）
    stage=2,                   # 1 在 Phase 子图解码，2 在原图 token 邻域解码
    compare_stages=False,      # True 仅额外评估另一种解码，训练只更新 stage 指定的一路
    checkpoint=r'D:\reconstruction\tiles\best.pt',
    resume=False,              # 跨阶段迁移保持 False。True 仅用于同阶段、同配置断点续训
    train_y=r'D:\dataset\train\linear', train_depth=r'D:\dataset\train\depth_gt',
    val_y=r'D:\dataset\val\linear', val_depth=r'D:\dataset\val\depth_gt',
    real_dir=r'D:\dataset\real', output=str(HERE/'runs'),
    block_hw=[56,56],          # 连续采样小块高、宽，必须为 14 的倍数
    grid_xy=[9,6],             # 横向 9 相、纵向 6 相。注意先 x 后 y
    grouped_sampling=True,     # True 相邻小块成组交错；False 恢复原版逐块交错。训练、测试保持相同
    random_local_decode=True,  # 仅 Stage 2 训练随机选窗，False 每步全图解码。测试、实拍始终全图
    train_decode_windows=12,   # 每帧无放回抽取的有效 DPT 窗口上限，不是 Phase 数或微批次大小
    phase_micro_batch=4,       # 每次一起送到 DINO 的完整子图数
    decode_hw=[714,882], decode_overlap_hw=[112,112],  # 仅第二阶段，单位为原图像素
    decode_micro_batch=2, checkpoint_activations=True,
    device='auto', precision='auto', attention_backend='sdpa',  # 支持 BF16 的 CUDA 用 bfloat16，其余 float32
    encoder='vits', da_model_type='metric', metric_max_depth=20., use_coordinate_prior=True,
    train_da='decoder',        # decoder 微调 DPT，all 同时微调编码器和坐标层。frozen 仅推理
    epochs=20, seed=41, train_prefetch=True, lr_encoder=1.e-6, lr_decoder=5.e-6,
    weight_decay=1.e-4, grad_clip=1., lr_scheduler='plateau',
    plateau_metric='mae_m', plateau_patience=3, plateau_factor=.5,
    plateau_threshold=.001, plateau_min_ratio=.02,
    depth_l1_weight=1., depth_edge_weight=.1, seam_flat_m=.02,
    depth_min=.6, depth_max=9., depth_scale=1., train_depth_policy='ignore',  # ignore 或 clip
    min_train_depth_percent=0., report_test_endpoints=True,
    sensor_hw=None, center_crop_hw=None, sim_origin_xy=None, real_origin_xy=None,
    input_encoding='linear', gain=1., black_level=0., white_level=None,
    sim_camera_profile='', real_camera_profile='', real_black_dn=None,
    real_dn_per_unit=None, real_white_dn=65504., repair_hot_pixels=True, allow_legacy_uint16=False,
    real_flat_correction=False, real_dark_tiff=r'D:\camera\dark.tiff',
    real_flat_tiff=r'D:\camera\white_5cm.tiff', real_flat_min_dn=16., real_dark_hot_dn=1000.,
    train_image_extensions=['.tif','.tiff'], val_image_extensions=['.tif','.tiff'],
    depth_extensions=['.tif','.tiff'], real_image_extensions=['.tif','.tiff','.png'],
    train_save_every=200, save_every=1, real_every=0,  # 训练期间每轮实拍设为 1
    train_eval_every=0, train_eval_max_frames=None,
    test_save_npz=False, real_save_npz=False, fast_reconstruction_export=True,
    plots=True, preview_width=640, error_max_m=1.,
)


def _validate(c):
    if c['mode'] not in ('check','train','sim','real','both'):
        raise ValueError(f"Invalid mode={c['mode']!r}")
    if type(c['stage']) is not int or c['stage'] not in (1,2):
        raise ValueError(f"stage must be 1 or 2, got {c['stage']!r}")
    for k in ('compare_stages','resume','checkpoint_activations','train_prefetch',
              'grouped_sampling','random_local_decode'):
        if type(c[k]) is not bool:
            raise ValueError(f'{k} must be a boolean, got {c[k]!r}')
    if c['resume'] and c['mode'] != 'train':
        raise ValueError('resume=True requires mode=train')
    if c['mode']=='train' and c['train_da']=='frozen':
        raise ValueError("For training, select train_da='decoder' or 'all'")
    if c['train_depth_policy'] not in ('ignore','clip'):
        raise ValueError("train_depth_policy must be 'ignore' or 'clip'")
    if not 0 < c['depth_min'] < c['depth_max'] < float('inf'):
        raise ValueError('Need 0 < depth_min < depth_max')
    train_depth_threshold(c)
    for k in ('phase_micro_batch','decode_micro_batch','train_decode_windows','epochs','save_every','train_eval_max_frames',
              'train_save_every','real_every','train_eval_every'):
        if k=='train_eval_max_frames' and c[k] is None:
            continue
        minimum = 0 if k in ('train_save_every','real_every','train_eval_every') else 1
        if type(c[k]) is not int or c[k] < minimum:
            raise ValueError(f'Expected {k} >= {minimum}, got {c[k]!r}')
    for k in ('lr_encoder','lr_decoder','grad_clip','depth_l1_weight','depth_edge_weight','weight_decay'):
        if not 0 <= c[k] < float('inf') or (not c[k] and k not in ('weight_decay','depth_edge_weight')):
            raise ValueError(f'Invalid {k}={c[k]!r}')
    BlockPhase((1,1), c['block_hw'], c['grid_xy'], grouped=c['grouped_sampling'])
    decode_plan((1,1), c)
    if c['precision'] not in ('auto','float32','float16','bfloat16'):
        raise ValueError("precision must be auto, float32, bfloat16 or float16")


def _device(c):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(dev if c['device']=='auto' else c['device'])
    if device.type == 'cpu':
        if c['precision']=='auto':
            c['precision']='float32'
        if c['precision'] != 'float32':
            raise ValueError('Set precision=float32 for CPU testing')
    elif device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError(f'Device unavailable: {device}. Select cpu or available cuda.')
    else:
        with torch.cuda.device(device):
            if c['precision']=='auto':
                c['precision']='bfloat16' if torch.cuda.is_bf16_supported() else 'float32'
            if c['precision']=='bfloat16' and not torch.cuda.is_bf16_supported():
                raise ValueError('This GPU does not support bfloat16')
    return device


def run(settings=None):
    for key in (settings or {}):
        if key not in SETTINGS:
            raise KeyError(f'Unknown run_block_phase.SETTINGS key {key!r}')
    c = {**BASE, **SETTINGS, **(settings or {})}
    c.update(spatial_mode='tiles', training_input='raw', depth_backend='da', expected_hw=None,
             resize_before_inference_crop=False, use_global_depth=False, use_refiner=False,
             phase_arch='legacy', phase_mask_mode='regular', psf_texture_weight=0.)
    _validate(c)
    mode = c['mode']
    if mode != 'check':
        device = _device(c)
        strategy = (f"random up to {c['train_decode_windows']} valid windows"
                    if mode == 'train' and c['stage'] == 2 and c['random_local_decode']
                    else 'full')
        print(f"[config] {device} {c['precision']}, stage={c['stage']}, grouped={c['grouped_sampling']}, "
              f"decode={strategy}, evaluation=full", flush=True)
    torch.manual_seed(c['seed'])
    def inputs(split):
        cfg = c if mode == 'train' else dict(c, train_y=None, train_depth=None)
        pairs = list_frames(cfg, split)
        if not pairs:
            raise ValueError(f'{split} has no matching files. Check folders and extensions.')
        return pairs
    training = inputs('train') if mode == 'train' else []
    sim = inputs('val') if mode in ('train','sim','both','check') else []
    real = inputs('real') if mode in ('real','both') or (mode=='train' and c['real_every']) else []
    if training:
        from train import check_split_overlap
        check_split_overlap([dict(image=y, depth=z) for y,z in training], sim, c, True, True)
    out = Path(c['output']).expanduser()/datetime.now().strftime(f"block_s{c['stage']}_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print('[output]', out, flush=True)
    _json(out/'settings.json', {k:c[k] for k in SETTINGS})
    from block_phase_da.sampling_check import audit
    for split, pairs in (('train',training), ('sim',sim), ('real',real)):
        if pairs:
            audit(read_frame(c, split, pairs[0]), c, out/'sampling'/split)
    if mode == 'check':
        return out
    net, arch, report, state = load_da(c, device)
    _json(out/'weight_load.json', report)
    if mode == 'train':
        train(net, arch, c, device, training, sim, real, out, state)
    else:
        if sim:
            evaluate(net, c, device, sim, 'sim', out/'test', True)
        if real:
            evaluate(net, c, device, real, 'real', out/'real', True)
    return out


if __name__ == '__main__':
    run()
