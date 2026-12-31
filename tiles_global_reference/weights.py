"""Strict import of pre-existing DA, native Tiles and GrayTiles checkpoints."""
from pathlib import Path

import torch

from model import DepthModel, SPECS, load_matching_tensors
from reconstruct_real import sampling_rule
from settings import SETTINGS, tiled
from tile_inference import tile_plan
from tiles_region_joint.network import GrayTiles
from tiles_region_joint.run_tiles import MODEL_KEYS, VERSION as JOINT_VERSION


def _kind(ck):
    if not isinstance(ck, dict) or not ck:
        raise ValueError('Expected a nonempty Tiles, joint or official DA weight dictionary')
    if 'joint' in ck or 'tiles_config' in ck:
        if ck.get('version') != JOINT_VERSION or not all(
                isinstance(ck.get(k), dict) for k in ('joint', 'tiles_config', 'settings')):
            raise ValueError(f'Expected {JOINT_VERSION} with joint, tiles_config and settings')
        return 'joint'
    if 'model' in ck or 'config' in ck:
        if not isinstance(ck.get('model'), dict) or not isinstance(ck.get('config'), dict):
            raise ValueError('Tiles checkpoint requires model, config and rule')
        if not tiled(ck['config']) or ck.get('rule') != sampling_rule(ck['config']):
            raise ValueError('Expected spatial_mode=tiles and matching native Tiles sampling rule')
        return 'tiles'
    raw = ck.get('state_dict', ck)
    if isinstance(raw, dict) and raw and all(torch.is_tensor(t) for t in raw.values()):
        return 'official'
    raise ValueError('Unknown checkpoint format. Provide a Tiles, joint or official DA checkpoint')


def build_base(c, arch):
    """Construct the selected baseline only. Never reopen paths from a saved config."""
    if c.get('pipeline') not in ('tiles', 'joint'):
        raise ValueError('build_base requires resolved pipeline=tiles or joint')
    if not tiled(arch) or arch.get('depth_backend', 'da') != 'da' or arch.get('phase_arch') == 'fusion':
        raise ValueError("Expected spatial_mode='tiles' and depth_backend='da'")
    if arch.get('encoder') not in SPECS:
        raise ValueError(f"Unsupported DA encoder={arch.get('encoder')!r}, choose from {list(SPECS)}")
    if arch.get('da_model_type', 'metric') == 'metric' and not arch.get('metric_max_depth'):
        raise ValueError('Metric DA requires metric_max_depth from its original training configuration')
    # Disable internal recomputation: the reference context is only bound during the outer forward.
    options = dict(SETTINGS, **arch)
    options.update(checkpoint_da_activations=False, freeze_da=False, freeze_encoder=False)
    tiles = DepthModel(options, load_pretrained=False)
    return GrayTiles(tiles, c) if c['pipeline'] == 'joint' else tiles


def load_base(c, path, state=None):
    """Return (CPU base, tiles_config, JSON report). Resolve the live geometry in c."""
    if not path:
        raise ValueError('A pretrained checkpoint path is required')
    path = Path(path).expanduser()
    if state is None:
        if not path.is_file():
            raise FileNotFoundError(f'Pretrained checkpoint not found: {path}')
        state = torch.load(path, map_location='cpu', weights_only=True)
    kind = _kind(state)
    expected = c.get('weights_kind', 'auto')
    if expected not in ('auto', kind):
        raise ValueError(f'weights_kind={expected!r} conflicts with detected {kind} weights in {path}')
    pipeline = c.get('pipeline', 'auto')
    if pipeline == 'auto':
        pipeline = 'joint' if kind == 'joint' else 'tiles'
    if pipeline not in ('tiles', 'joint'):
        raise ValueError("pipeline must be 'auto', 'tiles' or 'joint'")
    c['pipeline'] = pipeline
    if c.setdefault('train_tiles', 'decoder') not in ('frozen', 'decoder', 'all'):
        raise ValueError('train_tiles must be frozen, decoder or all')
    changes = {}
    if kind == 'official':
        # Bare state dictionaries do not encode the metric head's output scale.
        keys = ('encoder', 'da_model_type', 'metric_max_depth', 'use_refiner', 'use_coordinate_prior',
                'attention_backend', 'depth_min', 'depth_max', 'seed')
        arch = dict(SETTINGS, **{k: c[k] for k in keys if k in c})
        arch.update(spatial_mode='tiles', depth_backend='da', phase_arch='legacy')
        geometry = SETTINGS
        print(f"[weights] 官方 DA 裸权重没有深度类型和量程信息，采用当前设置 "
              f"encoder={arch['encoder']}, da_model_type={arch['da_model_type']}, "
              f"metric_max_depth={arch['metric_max_depth']} (relative 模式忽略上限)。"
              "建议用 train_tiles='decoder' 或 'all' 微调。相对深度的米制转换层需要训练。", flush=True)
    elif kind == 'tiles':
        arch = dict(state['config'])
        geometry = arch
    else:
        arch = dict(state['tiles_config'])
        geometry = state['settings']
        if pipeline == 'joint':
            for key in MODEL_KEYS:
                if key not in geometry:
                    raise ValueError(f'{path}: missing joint checkpoint settings.{key}')
                if key not in ('tile_hw', 'overlap_hw'):
                    if c.get(key) != geometry[key]:
                        changes[key] = dict(requested=c.get(key), effective=geometry[key])
                    c[key] = geometry[key]
    for key in ('tile_hw', 'overlap_hw'):
        saved = geometry.get(key, arch.get(key))
        value = saved if c.get(key) is None else c[key]
        if not isinstance(value, (tuple, list)):
            raise ValueError(f'Specify {key}=[height,width] or supply a checkpoint containing {key}')
        if saved is not None and list(value) != list(saved):
            changes[key] = dict(checkpoint=list(saved), effective=list(value))
        c[key] = list(value)
    tile_plan(c['tile_hw'], c)
    if kind == 'official':
        arch.update(tile_hw=c['tile_hw'], overlap_hw=c['overlap_hw'])
    if changes:
        print(f'[weights] 结构与窗口设置变化 {changes}', flush=True)

    base = build_base(c, arch)
    tiles = base.tiles if pipeline == 'joint' else base
    skipped = {}
    if kind == 'joint' and pipeline == 'tiles':
        target = tiles
        weights = {k[6:]: t for k, t in state['joint'].items() if k.startswith('tiles.')}
        skipped = {k: t.numel() for k, t in state['joint'].items() if not k.startswith('tiles.')}
    elif kind == 'joint':
        target, weights = base, state['joint']
    elif kind == 'tiles':
        target, weights = tiles, state['model']
    else:
        target, weights = tiles.da, state.get('state_dict', state)
    report = load_matching_tensors(target, weights, strict=True, source=str(path))
    total = sum(t.numel() for t in base.parameters())
    new = total - report['loaded_numel']
    reason = []
    if skipped:
        reason.append("pipeline='tiles' 仅提取 joint 中的 tiles.* 局部分支")
    if new and kind == 'official':
        reason.append('裸权重仅包含 DA，额外启用的坐标、米制转换及细化层使用初始值')
    if kind != 'joint' and pipeline == 'joint':
        reason.append('首次加入联合灰度校正分支，需要训练')
    report.update(source=str(path.resolve()), weights_kind=kind, pipeline=pipeline, changes=changes,
                  total_numel=total, skipped_numel=new, new_numel=new, skipped_source_numel=sum(skipped.values()),
                  skipped_source=skipped, reasons=reason)
    print(f"[weights] {kind} → {pipeline} 基线加载 {report['loaded_numel']:,}/{total:,} (numel)，"
          f"新增 {new:,}，跳过源参数 {sum(skipped.values()):,}。{'。'.join(reason)}", flush=True)
    return base, arch, report
