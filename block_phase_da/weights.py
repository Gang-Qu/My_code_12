"""Import the complete DA path for both block sampling experiments."""
from pathlib import Path

import torch

from model import DepthModel, SPECS, load_matching_tensors
from settings import SETTINGS


VERSION = 'block-phase-da-v1'
_LEGACY_GEOMETRY = ('block_hw', 'grid_xy', 'decode_hw', 'decode_overlap_hw')
GEOMETRY = _LEGACY_GEOMETRY + ('grouped_sampling',)


def _source(ck):
    """Return kind, state, architecture metadata and the DA wrapper prefix."""
    if not isinstance(ck, dict) or not ck:
        raise ValueError('checkpoint 必须是非空权重字典')
    version = ck.get('version')
    if version == VERSION:
        return 'block_phase', ck.get('model'), ck.get('arch'), ''
    if version == 'tiles-gray-joint-v1':
        return 'joint', ck.get('joint'), ck.get('tiles_config'), 'tiles.'
    if version == 'reference-da-patches-v1':
        return 'reference_da', ck.get('model'), ck.get('tiles_config'), 'tiles.'
    if version == 'tiles-global-reference-v1':
        pipeline = ck.get('geometry', {}).get('pipeline')
        if pipeline not in ('joint', 'tiles'):
            raise ValueError(f'无法定位方案 E 的 DA，geometry.pipeline={pipeline!r}')
        prefix = 'base.tiles.' if pipeline == 'joint' else 'base.'
        return 'reference', ck.get('model'), ck.get('tiles_config'), prefix
    if version == 'reference-patches-v1':
        raise ValueError('reference_only 仅含 CNN，不含 DA 编码器和解码器')
    if 'model' in ck and isinstance(ck.get('config'), dict):
        mode = ck['config'].get('spatial_mode', 'phase')
        if mode not in ('tiles', 'phase'):
            raise ValueError(f'未知源模型 spatial_mode={mode!r}')
        return mode, ck['model'], ck['config'], ''
    raw = ck.get('state_dict', ck)
    if isinstance(raw, dict) and all(torch.is_tensor(t) for t in raw.values()):
        return 'official', raw, None, ''
    raise ValueError(f'未识别 DA 权重结构，version={version!r}')


def _geometry(c, ck, kind):
    if c['resume'] and (kind != 'block_phase' or c['mode'] != 'train'):
        raise ValueError(f'resume=True 仅允许 mode=train 并使用 {VERSION} 训练检查点')
    if kind != 'block_phase':
        return {}, {}
    saved = ck.get('geometry')
    if (ck.get('stage') not in (1, 2) or not isinstance(saved, dict)
            or not all(k in saved for k in _LEGACY_GEOMETRY)):
        raise ValueError(f'{VERSION} 需要 stage 及原有 geometry 字段 {_LEGACY_GEOMETRY}')
    # Before grouped sampling all v1 checkpoints used regular interleaving.
    # A missing flag means exactly False, even if the current run defaults to True.
    saved = {'grouped_sampling': False, **saved}
    c = {'grouped_sampling': False, **c}
    for label, cfg in (('checkpoint.geometry', saved), ('settings', c)):
        if type(cfg['grouped_sampling']) is not bool:
            raise ValueError(f"{label}.grouped_sampling 必须为布尔值，收到 {cfg['grouped_sampling']!r}")
    changes = {}
    for key, old in [('stage', ck['stage'])] + [(k, saved[k]) for k in GEOMETRY]:
        current = c[key]
        if isinstance(old, tuple):
            old = list(old)
        if isinstance(current, tuple):
            current = list(current)
        if old != current:
            changes[key] = dict(checkpoint=old, effective=current)
    if c['resume']:
        if changes:
            raise ValueError(f'resume=True 需要相同的 stage 和 geometry，冲突 {changes}')
        if not isinstance(ck.get('trainer'), dict) or not ck['trainer']:
            raise ValueError('resume=True 需要已保存的 trainer 训练状态')
        return changes, ck['trainer']
    if changes:
        print(f'[weights] 仅迁移模型，采用本次阶段与几何设置 {changes}', flush=True)
    return changes, {}


def load_da(c, device):
    """Return (DepthModel, portable arch, load report, optional resume state)."""
    if c['train_da'] not in ('frozen', 'decoder', 'all'):
        raise ValueError('train_da 必须是 frozen、decoder 或 all')
    if not c.get('checkpoint'):
        raise ValueError('checkpoint 需要填写 DA 或 My_code_12 模型路径')
    path = Path(c['checkpoint']).expanduser()
    ck = torch.load(path, map_location='cpu', weights_only=True)
    kind, state, saved, prefix = _source(ck)
    changes, trainer = _geometry(c, ck, kind)
    if not isinstance(state, dict) or not state or not all(
            isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError(f'{path} 的 {kind} 权重应为非空 state_dict')
    if all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    if kind == 'official':
        saved = c
        print('[weights] 裸 DA 权重无量程元数据，请核对 da_model_type 和 metric_max_depth。', flush=True)
        if (path.stem.lower() in {f'depth_anything_v2_{s}' for s in SPECS}
                and c['da_model_type'] != 'relative'):
            raise ValueError('官方相对深度文件名与 da_model_type 冲突，请检查权重类型和路径')
        if c['da_model_type'] == 'relative' and (c['mode'] != 'train' or c['train_da'] == 'frozen'):
            raise ValueError('裸 relative DA 无米制转换权重，请先用 train_da=decoder 或 all 训练')
    elif not isinstance(saved, dict) or saved.get('depth_backend', 'da') != 'da':
        raise ValueError(f'{path} 缺少 DA 架构配置或 depth_backend 非 da')

    # Never inherit a previous run's paths, crop, sampling, freezing or optimizer settings.
    arch = dict(encoder=saved.get('encoder'), da_model_type=saved.get('da_model_type', 'metric'),
                metric_max_depth=saved.get('metric_max_depth'),
                use_coordinate_prior=saved.get('use_coordinate_prior', prefix+'coord_embed.weight' in state),
                depth_min=c['depth_min'], depth_max=c['depth_max'], attention_backend=c['attention_backend'],
                seed=c['seed'], depth_backend='da', spatial_mode='tiles', use_refiner=False,
                phase_arch='legacy', phase_mask_mode='regular', phase_mask_seed=c['seed'],
                freeze_da=False, freeze_encoder=False, checkpoint_da_activations=False)
    if arch['encoder'] not in SPECS:
        raise ValueError(f"无效 encoder={arch['encoder']!r}，可用 {list(SPECS)}")
    if arch['da_model_type'] == 'metric' and not arch['metric_max_depth']:
        raise ValueError('metric DA 必须提供原始训练的 metric_max_depth')
    print(f"[weights] {kind} encoder={arch['encoder']} da_model_type={arch['da_model_type']} "
          f"metric_max_depth={arch['metric_max_depth']} coordinate={arch['use_coordinate_prior']}", flush=True)
    weights, skipped, reasons = {}, {}, []
    for name, tensor in state.items():
        local = name[len(prefix):]
        if not name.startswith(prefix):
            reason = f'仅迁移 {prefix}，跳过外层联合校正或跨块融合'
        elif kind not in ('official', 'block_phase') and local.startswith(('refiner.', 'phase_fusion.', 'mask.')):
            reason = f"新实验禁用旧 {local.split('.')[0]} 模块"
        else:
            weights[local] = tensor
            continue
        skipped[name] = tensor.numel()
        if reason not in reasons:
            reasons.append(reason)

    tiles = DepthModel(dict(SETTINGS, **arch), load_pretrained=False)
    target = tiles.da if kind == 'official' else tiles
    report = load_matching_tensors(target, weights, strict=True, source=str(path))
    total = sum(p.numel() for p in tiles.parameters())
    new = total - report['loaded_numel']
    if new:
        reasons.append('裸 DA 不含附加层，启用的坐标层从零初始化，若为相对深度则需训练米制转换层')
    tune = c['train_da']
    tiles.requires_grad_(tune == 'all')
    tiles.freeze_encoder = tune != 'all'
    tiles.freeze_depth = tune == 'frozen'
    if tune == 'decoder':
        tiles.da.depth_head.requires_grad_(True)
        if tiles.calibration is not None:
            tiles.calibration.requires_grad_(True)
    tiles.to(device).train(c['mode'] == 'train')
    report.update(source=str(path.resolve()), weights_kind=kind, changes=changes, reasons=reasons,
                  total_numel=total, skipped_numel=new, new_numel=new, skipped_source=skipped,
                  skipped_source_numel=sum(skipped.values()), train_da=tune,
                  trainable_numel=sum(p.numel() for p in tiles.parameters() if p.requires_grad))
    print(f"[weights] 加载 {report['loaded_numel']:,}/{total:,} (numel)，新增 {new:,}，"
          f"跳过源张量 {len(skipped)} 个共 {sum(skipped.values()):,}，"
          f"可训练 {report['trainable_numel']:,}。{'。'.join(reasons)}", flush=True)
    return tiles, arch, report, trainer
