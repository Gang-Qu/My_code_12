"""Edit SETTINGS in this file and run it directly from any working directory."""
from datetime import datetime
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data import train_depth_threshold
from optical_stage2.frames import list_frames
from settings import SETTINGS as BASE, validate_spatial
from tiles_region_joint import run_tiles as joint
from tiles_region_joint.physics import PhysicsLoss
from tiles_global_reference.engine import restore, train
from tiles_global_reference.evaluation import evaluate


SETTINGS = dict(
    mode='train',  # train / sim / real / both / physics_check
    checkpoint=r'D:\reconstruction\tiles\best.pt',  # 原 Tiles、Joint、DA 或本目录的 .pt
    pipeline='auto',  # 全场随机小块 + 预训练 DA 选 reference_da，其他 auto / tiles / joint / reference_only
    weights_kind='auto',  # auto / tiles / joint / official / reference / reference_only / reference_da
    resume=False,  # 仅本目录逐轮权重能恢复优化器，epochs 为目标总轮数
    train_y=r'D:\dataset\train\linear', train_depth=r'D:\dataset\train\depth_gt',
    val_y=r'D:\dataset\val\linear', val_depth=r'D:\dataset\val\depth_gt',
    real_dir=r'D:\dataset\real', output=str(HERE/'runs'),
    device='auto', precision='float32',  # CUDA 可选 bfloat16 或 float16
    seed=41, epochs=20,
    # 新增共享参考块。仅使用本帧测量和有效测量掩码，推理时固定取样
    use_references=True, compare_without_references=False,
    reference_grid_hw=[8,16], reference_patch_hw=[112,112],
    # reference_da 和 reference_only 均只训练上面网格采样的小块，无大窗
    reference_overlap_hw=None,  # None 为块高、宽各 1/4，也可填 [28,28]
    reference_inference_batch=64,  # 分批解码，所有小块共享同一组全场特征
    da_patch_micro_batch=16,  # reference_da 训练每批送入 DINOv2 / DPT 的小块数
    da_context_levels=[2,3,4],  # reference_da 的四级 DPT 输入中参与全场交互的级别
    reference_layers=[6,9,12],  # 仅旧 tiles / joint 方案的 DINOv2 注入层
    reference_width=128, reference_heads=4,
    # 旧权重自带 DA 架构。以下 DA 结构参数仅供官方裸权重使用
    encoder='vits', da_model_type='metric', metric_max_depth=20.,
    use_coordinate_prior=True, use_refiner=False, attention_backend='sdpa',
    train_tiles='decoder',  # 也控制 reference_da。frozen 冻结原 DA / decoder 微调 DPT / all 全部训练
    train_joint_head=True, joint_controls=True,  # 仅 Joint 路径
    tile_hw=None, overlap_hw=None,  # None 继承权重中的窗口和重叠
    batch_size=2,  # 纯 tiles 每组窗口数，配对时为偶数。Joint 由 layout 决定，小块模式由 reference_grid_hw 决定
    layout='quad',  # Joint 的 quad 或 pair
    tile_micro_batch=2, inference_batch_size=1, train_batches_per_frame=1,
    tile_accum_steps=1, tile_boundary_probability=.25, train_prefetch=True,
    checkpoint_tiles=False,  # 重算减小训练激活显存
    use_global_depth=None,  # 纯 Tiles 旧版全图粗深度开关，None 沿用权重
    global_max_side=None, global_grid_hw=None, global_blend=None, global_loss_weight=None,
    tile_bias_strength=None, tile_bias_limit_m=None, report_tile_consistency=True,
    lr_reference=3e-4, lr_encoder=1e-6, lr_decoder=5e-6, lr_head=3e-4,
    weight_decay=1e-4, grad_clip=1., lr_scheduler='plateau',
    plateau_metric='mae_m', plateau_patience=3, plateau_factor=.5,
    plateau_threshold=.001, plateau_min_ratio=.02,
    depth_l1_weight=1., depth_edge_weight=.1, overlap_loss_weight=.1,
    w_region=None,  # None 在原 Tiles 取 0，Joint 取 0.2
    w_scene=.2, w_boundary=.05, cell_px=8, graph_strength=2.,
    hops=[1,2,4,8,16,32,1], cell_min_valid=.5, target_coverage=.95,
    edge_gap_m=.10, edge_positive_weight=4., region_jump_m=.15,
    region_min_side_px=64, region_min_overlap_px=16,
    # 仿真物理损失为可选项。关闭时完全不依赖 PSF 权重或清晰图
    w_physics=0., physics_every=4, physics_rois=2, physics_roi_hw=[128,128],
    basis_root=str(HERE.parents[1]/'My_code_11'/'psf_global_basis'),
    basis_checkpoint='', clean_dir='', clean_mode='source',
    clean_resize_hw=None, clean_intensity_encoding='auto', clean_black_dn=0., clean_white_dn=None,
    physics_block_hw=[1,1], physics_tile_pixels=4096, physics_texture_min=.005,
    physics_check_mae=.001, physics_probe_m=.1, physics_check_frames=3,
    # 原始像元尺度，不缩放。裁剪起点为传感器 1 基 [x,y]，优先核对 TIFF 元数据
    depth_min=.6, depth_max=9., depth_scale=1., train_depth_policy='ignore',
    min_train_depth_percent=0., report_test_endpoints=True, sensor_hw=None, center_crop_hw=None,
    sim_origin_xy=None, real_origin_xy=None, input_encoding='linear',
    gain=1., black_level=0., white_level=None,
    sim_camera_profile='', real_camera_profile='', real_black_dn=None,
    real_dn_per_unit=None, real_white_dn=65504., repair_hot_pixels=True, allow_legacy_uint16=False,
    real_flat_correction=False, real_dark_tiff=r'D:\camera\dark.tiff',
    real_flat_tiff=r'D:\camera\white_5cm.tiff', real_flat_min_dn=16., real_dark_hot_dn=1000.,
    train_image_extensions=['.tif','.tiff'], val_image_extensions=['.tif','.tiff'],
    depth_extensions=['.tif','.tiff'], real_image_extensions=['.tif','.tiff','.png'],
    train_save_every=200, save_every=1, real_every=0,  # 实拍每轮设 1，0 关闭
    train_eval_every=0, train_eval_max_frames=None,
    test_save_npz=True, real_save_npz=True, fast_reconstruction_export=True,
    plots=True, save_depth_tiff=False,  # 仅指 Joint 对照目录的额外副本，主目录固定输出米制 TIFF
    preview_width=640, error_max_m=1.,
    seam_band_px=12, seam_flat_m=.02,
)


def validate(c):
    # Use the existing validators for shared losses. The entry point has one checkpoint.
    joint._validate(dict(c, joint_checkpoint=c['checkpoint']))
    train_depth_threshold(c)
    if c['mode'] == 'physics_check':
        return
    is_joint = c['pipeline'] == 'joint'
    if is_joint and (c['use_global_depth'] or c['tile_bias_strength']):
        raise ValueError('Joint uses its own overview and graph. Disable use_global_depth and tile_bias_strength.')
    if is_joint and min(c['overlap_hw']) < 1:
        raise ValueError('Joint requires overlap_hw > 0 on both axes')
    if not is_joint and c['w_region'] and not c['overlap_loss_weight']:
        raise ValueError('w_region needs paired Tiles windows. Set overlap_loss_weight > 0.')
    if c['compare_without_references'] and not c['use_references']:
        raise ValueError('compare_without_references=True requires use_references=True')
    if not 0 < c['lr_reference'] < float('inf'):
        raise ValueError('lr_reference must be positive and finite')
    for key in ('train_eval_every','train_eval_max_frames'):
        val = c[key]
        if key == 'train_eval_max_frames' and val is None:
            continue
        if type(val) is not int or val < int(key == 'train_eval_max_frames'):
            raise ValueError(f'Invalid {key}={val!r}')
    for key in ('use_references','compare_without_references','resume','checkpoint_tiles','train_joint_head'):
        if type(c[key]) is not bool:
            raise ValueError(f'{key} must be True or False')
    cfg = dict(c, batch_size=2, overlap_loss_weight=1.) if is_joint else c
    validate_spatial(cfg, training=c['mode']=='train')


def run(settings=None):
    for key in (settings or {}):
        if key not in SETTINGS:
            raise KeyError(f'Unknown run_reference.SETTINGS key {key!r}')
    c = {**BASE, **joint.SETTINGS, **SETTINGS, **(settings or {})}
    # A previous Phase or PSF experiment in the parent settings must not switch this sampler.
    c.update(spatial_mode='tiles', training_input='raw', depth_backend='da', phase_arch='legacy',
             phase_mask_mode='fixed', psf_texture_weight=0., expected_hw=None,
             resize_before_inference_crop=False)
    mode = c['mode']
    if mode not in ('train','sim','real','both','physics_check'):
        raise ValueError(f'Invalid mode={mode!r}')
    if c['resume'] and mode != 'train':
        raise ValueError('resume=True only applies to mode=train')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if c['device']=='auto' else c['device'])
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
        if c['precision'] != 'float32':
            raise ValueError('Use precision=float32 on CPU')
    elif device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError(f'{device} unavailable. Choose cpu or available cuda.')
    else:
        with torch.cuda.device(device):
            if c['precision']=='bfloat16' and not torch.cuda.is_bf16_supported():
                raise ValueError('Selected CUDA device does not support bfloat16')
    torch.manual_seed(c['seed'])
    if mode == 'physics_check':
        c.update(w_region=0., pipeline='tiles')
        net = None
    else:
        net, arch, load_report, state = restore(c, device)
    validate(c)

    def inputs(split):
        options = c
        if mode != 'train':
            other = 'val' if split=='train' else 'train'
            options = dict(c, **{other+'_y':None,other+'_depth':None})
        pairs = list_frames(options,split)
        if not pairs:
            raise ValueError(f'{split} contains no input files. Check paths and extensions.')
        return pairs
    training = inputs('train') if mode in ('train','physics_check') else []
    sim = inputs('val') if mode in ('train','sim','both') else []
    real = inputs('real') if mode in ('real','both') or (mode=='train' and c['real_every']) else []
    if mode == 'train':
        from train import check_split_overlap
        check_split_overlap([dict(image=y, depth=z) for y,z in training], sim, c, True, True)
    out = Path(c['output']).expanduser()/datetime.now().strftime('reference_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    print('[output]', out, flush=True)
    op = None
    if mode == 'physics_check' or (mode=='train' and c['w_physics'] > 0):
        op = PhysicsLoss(c, device)
        if c['sensor_hw'] is None:
            c['sensor_hw'] = list(op.sensor)
        elif tuple(c['sensor_hw']) != op.sensor:
            raise ValueError(f"sensor_hw={c['sensor_hw']} differs from Global Basis {op.sensor}")
    joint._json(out/'settings.json', {k:c[k] for k in SETTINGS})
    if mode == 'physics_check':
        joint._physics_check(op, c, training, device, out)
        return out
    joint._json(out/'weight_load.json', load_report)
    if mode == 'train':
        train(net, arch, c, device, training, sim, real, out, state, op)
    else:
        if sim:
            evaluate(net, c, device, sim, 'sim', out/'test', True)
        if real:
            evaluate(net, c, device, real, 'real', out/'real', True)
    return out


if __name__ == '__main__':
    run()
