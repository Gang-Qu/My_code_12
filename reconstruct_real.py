"""Reconstruct calibrated measurements with native tiles or full-frame interleaving."""
from datetime import datetime
from time import perf_counter
import json
from pathlib import Path

import torch

from data import (real_image_files, measurement, resize_measurement,
                  center_region, apply_sensor_crop)
from model import DepthModel, load_matching_tensors
from outputs import save_result
from sampling import RULE, LEGACY_RULE, LEARNED_RULE, REGULAR_RULE, phase_plan
from settings import SETTINGS, tiled, validate_spatial
from tile_inference import tile_plan, tiled_predict

CHECKPOINT = None  # legacy script override; prefer settings.py inference_checkpoint

# 独立实拍、tiles_region_joint 和 compare_measurements 共用。开启后替代 JSON 和手动黑电平/增益。
REAL_FLAT = dict(
    real_flat_correction=False,  # True 时逐像素计算 (实拍 - 暗场) / (平场 - 暗场)
    real_dark_tiff=r'D:\camera\dark.tiff',
    real_flat_tiff=r'D:\camera\white_5cm.tiff',  # 可换为 3 cm 平场做对照
    real_flat_min_dn=16.,        # 扣暗场后低于此值的平场像素不参与除法
    real_dark_hot_dn=1000.,      # 暗场达到此值视为坏点，None 关闭此项
)


def inference_options(settings):
    return {key: settings[key] for key in (
        'inference_batch_size', 'inference_precision', 'fast_reconstruction_export',
        'profile_reconstruction', 'save_sampling_preview')}


@torch.no_grad()
def reconstruct(net, y, c, device, return_coords=False, *, meta=None):
    image = torch.from_numpy(y).to(device)
    precision = c.get('inference_precision', 'float32')
    if precision not in ('float32', 'float16', 'bfloat16'):
        raise ValueError('inference_precision must be float32, float16 or bfloat16')
    amp = precision != 'float32'
    if amp and image.device.type != 'cuda':
        raise ValueError('低精度推理需要 CUDA；当前设备请设 inference_precision=float32')
    if precision == 'bfloat16':
        with torch.cuda.device(image.device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError('当前 CUDA 设备不支持 bfloat16')
    chunk = c['inference_batch_size']
    if type(chunk) is not int or chunk < 1:
        raise ValueError('inference_batch_size must be a positive integer')
    with torch.autocast(device_type=image.device.type, enabled=amp, dtype=getattr(torch, precision)):
        if tiled(c):
            validate_spatial(c)
            if return_coords:
                raise ValueError('tiles uses tile_plan, not a phase coordinate array')
            if meta is None and (c.get('sensor_hw') or c.get('sim_origin_xy') or c.get('real_origin_xy')):
                raise ValueError('Pass meta with sensor_origin_yx and sensor_hw for cropped measurements')
            origin = (0, 0) if meta is None else meta['sensor_origin_yx']
            sensor = y.shape if meta is None else meta['sensor_hw']
            report = meta if c.get('report_tile_consistency') else None
            return tiled_predict(net, image, c, origin, sensor, diagnostics=report).cpu().numpy()
        options = {}
        if c.get('phase_arch') == 'fusion':
            if meta is None and any(c.get(k) is not None for k in
                                    ('sensor_hw', 'sim_origin_xy', 'real_origin_xy', 'center_crop_hw')):
                raise ValueError('Pass sensor_origin_yx and sensor_hw in meta for phase fusion crops')
            if meta is not None:
                options = dict(sensor_origin_yx=meta['sensor_origin_yx'], sensor_hw=meta['sensor_hw'])
        result = net.forward_frame(image, chunk, return_coords=return_coords, **options)
    z = result[0] if return_coords else result
    if not z.isfinite().all():
        raise FloatingPointError('Nonfinite full-frame depth')
    pred = z.float().cpu().numpy()
    return (pred, result[1].cpu().numpy()) if return_coords else pred


def sampling_rule(c):
    if tiled(c):
        return 'native-sensor-tiles-v1'
    if c['phase_mask_mode'] == 'learned':
        return LEARNED_RULE
    if c['phase_mask_mode'] == 'regular':
        return REGULAR_RULE
    return RULE if 'phase_grid_xy' in c else LEGACY_RULE


def geometry(y, c, meta=None):
    if tiled(c):
        return {**(meta or {}), 'hw': list(y.shape), 'rule': sampling_rule(c),
                'tile_plan': tile_plan(y.shape, c),
                'tile_bias_strength': c.get('tile_bias_strength', 0.),
                'tile_bias_limit_m': c.get('tile_bias_limit_m', .5),
                'global_depth': global_options(c),
                'coordinate_origin': 'sensor top-left, zero-based y,x. Window starts relative to ROI.'}
    grid = c.get('phase_grid_xy', [4, 2])
    return {'hw': list(y.shape), **(meta or {}),
            'rule': sampling_rule(c),
            'phase_grid_xy': grid, 'phase_plan': phase_plan(y.shape, grid),
            'phase_arch': c.get('phase_arch', 'legacy'),
            'coordinate_origin': ('sensor top-left, zero-based y,x. Sampling indices relative to ROI.'
                                  if c.get('phase_arch') == 'fusion' else 'crop top-left, zero-based y,x')}


def run_real(net, c, folder, device):
    c = {**REAL_FLAT, **c}
    validate_spatial(c)
    net.eval()
    reports = []
    for i, image in enumerate(real_image_files(c)):
        start = perf_counter()
        native_coords = tiled(c) or c.get('phase_arch') == 'fusion' or c.get('phase_require_full_sensor')
        sensor_meta = {} if native_coords else None
        y, valid = measurement(image, c, real=True, sensor_meta=sensor_meta)
        source_hw = y.shape
        if c.get('resize_before_inference_crop', False):
            y, valid = resize_measurement(y, valid, c['expected_hw'])
        region, meta = center_region(source_hw, y.shape, c)
        if sensor_meta is not None:
            apply_sensor_crop(meta, sensor_meta, require_full=c.get('phase_require_full_sensor', False))
        y = y[region]
        valid = valid[region]
        meta['usable_fraction'] = float(valid.mean())
        meta['real_camera_profile'] = '' if c['real_flat_correction'] else str(c.get('real_camera_profile') or '')
        if c['real_flat_correction']:
            meta['flat_correction'] = {k: str(c[k]) if k.endswith('_tiff') else c[k] for k in REAL_FLAT}
        meta['real_origin_xy'] = c.get('real_origin_xy')
        if not valid.any():
            raise ValueError(f'{image}: no usable data in center crop')
        print(f"[real] {image.name} linear min/mean/max={y.min():.5g}/{y.mean():.5g}/{y.max():.5g}, "
              f"usable={valid.mean():.2%}", flush=True)
        ready = perf_counter()
        z = (reconstruct(net, y, c, device, meta=meta)
             if tiled(c) or c.get('phase_arch') == 'fusion' else reconstruct(net, y, c, device))
        inferred = perf_counter()
        save_result(folder, f'{i:04d}_{image.stem}', y, z, geometry(y, c, meta), c, measurement_valid=valid)
        if 'tile_consistency' in meta:
            reports.append(dict(file=image.name, **meta['tile_consistency']))
        if c.get('profile_reconstruction'):
            print(f'{image.name} {y.shape}: read/crop={ready-start:.3f}s '
                  f'reconstruct={inferred-ready:.3f}s export={perf_counter()-inferred:.3f}s', flush=True)
    if reports:
        data = dict(global_depth=global_options(c), tile_hw=c['tile_hw'], overlap_hw=c['overlap_hw'],
                    tile_bias_strength=c.get('tile_bias_strength', 0.),
                    tile_bias_limit_m=c.get('tile_bias_limit_m', .5),
                    per_image=reports)
        (Path(folder)/'tile_consistency.json').write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def global_options(c):
    return {k: c.get(k, SETTINGS[k]) for k in (
        'use_global_depth', 'global_max_side', 'global_grid_hw', 'global_blend', 'global_loss_weight')}


def resolve_global(config, settings):
    """Old checkpoints stay local by default. Explicit A/B tests require no extra weights."""
    override = settings.get('inference_global_depth')
    if override is not None and type(override) is not bool:
        raise ValueError('inference_global_depth must be None, True or False')
    if override is True:
        config.update(global_options(settings))
    if override is not None:
        config['use_global_depth'] = override
    config['inference_global_depth'] = override
    config['report_tile_consistency'] = settings.get('report_tile_consistency', False)
    if tiled(config):
        for key in ('tile_bias_strength', 'tile_bias_limit_m'):
            if key in settings:
                config[key] = settings[key]
        print(f"[global] enabled={config.get('use_global_depth', False)} "
              f"source={'checkpoint/config' if override is None else 'override'} "
              f"tile_bias_strength={config.get('tile_bias_strength', 0.)} "
              f"report_tile_consistency={config['report_tile_consistency']}", flush=True)


def load_checkpoint(path, device, *, strict=True, report_path=None):
    if type(strict) is not bool:
        raise ValueError('strict_inference_weights must be True or False')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['rule'] != sampling_rule(ck['config']):
        raise ValueError('Incompatible sampling rule')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(ck['config'].get('seed', 41))
        net = DepthModel(ck['config'], load_pretrained=False)
    report = load_matching_tensors(net, ck['model'], strict=strict, source=str(path))
    if getattr(net, 'phase_fusion', None) is not None and any(
            'phase_fusion.' + name not in report['loaded'] for name in net.phase_fusion.state_dict()):
        raise ValueError(f'{path}: incomplete phase_fusion.* in inference_checkpoint; use a complete fusion model')
    if not report['loaded']:
        raise ValueError(f'{path}: 没有匹配当前模型的权重张量')
    report.update(source=str(Path(path).resolve()), strict_inference_weights=strict)
    net.weight_load = report
    if not strict:
        print(f"推理权重：从 {path} 匹配 {len(report['loaded'])}/{len(net.state_dict())} 个张量", flush=True)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    return net.to(device).eval(), dict(ck['config'])


def resolve_inference_geometry(net, config, settings):
    """Separate checkpoint architecture from selection of the current physical ROI."""
    source = settings.get('inference_geometry', 'auto')
    if source not in ('auto', 'settings', 'checkpoint'):
        raise ValueError("inference_geometry must be 'auto', 'settings' or 'checkpoint'")
    old_tiles = tiled(config)
    fusion = config.get('phase_arch') == 'fusion'
    if source != 'checkpoint' and settings.get('phase_arch') == 'fusion' and not fusion:
        raise ValueError("This inference_checkpoint has no phase fusion head. Train with phase_arch='fusion' "
                         "first, or set inference_geometry='checkpoint' to run the saved architecture.")
    if fusion and source == 'settings':
        if tiled(settings):
            raise ValueError("A trained phase fusion model requires spatial_mode='phase'")
        for key in ('phase_grid_xy', 'phase_mask_mode', 'phase_mask_seed'):
            if config[key] != settings[key]:
                raise ValueError(f'{key} conflicts with the trained phase fusion layout. '
                                 "Use inference_geometry='checkpoint' or keep the trained sampling layout.")
    # Preserve a phase checkpoint if the script was left at the tiles default.
    current = source == 'settings' or (source == 'auto' and not fusion and (old_tiles or not tiled(settings)))
    config.pop('phase_require_full_sensor', None)
    if current:
        if old_tiles != tiled(settings):
            print('[geometry] 跨采样方式推理仅作对照，建议用相同采样模式重新训练。', flush=True)
            if config.get('use_coordinate_prior'):
                phase = settings if old_tiles else config
                if phase.get('expected_hw') is not None or phase.get('center_crop_hw') is not None:
                    raise ValueError("A coordinate prior can transfer only with an uncropped, unscaled phase "
                                     "frame. Use expected_hw=None and center_crop_hw=None for full sensor "
                                     "phase, replay inference_geometry='checkpoint', or fine-tune first.")
                # A whole unscaled phase plane has the same normalized y,x as tiles.
                config['phase_require_full_sensor'] = old_tiles
        for key in ('spatial_mode', 'expected_hw', 'resize_before_inference_crop',
                    'center_crop_hw', 'tile_hw', 'overlap_hw'):
            if key in settings:
                config[key] = settings[key]
        if source == 'settings' or settings.get('sensor_hw') is not None:
            config['sensor_hw'] = settings.get('sensor_hw')
        if tiled(config):
            config['phase_mask_mode'] = 'fixed'
        elif config['phase_mask_mode'] == 'learned':
            if source == 'settings':
                for key in ('phase_mask_mode', 'phase_grid_xy', 'phase_mask_seed', 'mask_tile_hw'):
                    if config[key] != settings[key]:
                        raise ValueError(f'{key} cannot change for a learned phase mask')
        else:
            mode = settings['phase_mask_mode']
            if mode not in ('fixed', 'regular'):
                raise ValueError('phase_mask_mode=learned requires a trained learned-mask checkpoint')
            grid = settings['phase_grid_xy']
            phase_plan((1, 1), grid)
            if type(settings['phase_mask_seed']) is not int or settings['phase_mask_seed'] < 0:
                raise ValueError('Check phase_grid_xy and phase_mask_seed for fixed phase inference')
            if not old_tiles and (config.get('phase_grid_xy') != grid or config['phase_mask_mode'] != mode
                                  or config.get('phase_mask_seed') != settings['phase_mask_seed']):
                print("[geometry] phase 采样配置与权重不同。复现训练配置请设 inference_geometry='checkpoint'。",
                      flush=True)
            net.grid_xy = tuple(grid)
            net.mask_seed = settings['phase_mask_seed']
            net.mask_mode = mode
            config.update(phase_grid_xy=list(grid), phase_mask_seed=net.mask_seed, phase_mask_mode=mode)
        if not tiled(config):
            config['phase_refine_rows'] = settings.get('phase_refine_rows', 0)
            net.phase_refine_rows = config['phase_refine_rows']
    config['inference_geometry'] = 'settings' if current else 'checkpoint'
    resolve_global(config, settings)
    validate_spatial(config)
    layout = (f"tile_hw={config['tile_hw']} overlap_hw={config['overlap_hw']}" if tiled(config)
              else f"phase_grid_xy={config.get('phase_grid_xy', [4, 2])}")
    print(f"[geometry] {config['inference_geometry']} {sampling_rule(config)} "
          f"phase_arch={config.get('phase_arch', 'legacy') if not tiled(config) else 'n/a'} "
          f"center_crop_hw={config.get('center_crop_hw')} {layout}", flush=True)


def inference_model(settings, report_path):
    settings = {**REAL_FLAT, **settings}
    path = settings.get('inference_checkpoint') or CHECKPOINT
    strict = settings['strict_inference_weights']
    if path:
        net, config = load_checkpoint(path, settings['device'], strict=strict, report_path=report_path)
        # Sensor calibration belongs to the current acquisition, independent of model weights.
        for key in ('real_camera_profile', 'real_origin_xy', 'real_black_dn', 'real_dn_per_unit',
                    'real_white_dn', 'repair_hot_pixels', 'sim_camera_profile', 'real_dir', 'real_image_extensions',
                    *REAL_FLAT):
            if key in settings:
                config[key] = settings[key]
            elif key in SETTINGS:
                config[key] = SETTINGS[key]
            else:
                # Let the reader use its built-in default for older settings files.
                config.pop(key, None)
        config.update(inference_options(settings))
        if settings.get('inference_geometry') == 'settings' or settings.get('sim_origin_xy') is not None:
            config['sim_origin_xy'] = settings.get('sim_origin_xy')
        resolve_inference_geometry(net, config, settings)
        return net, config, Path(path).stem
    if settings.get('phase_arch') == 'fusion':
        raise ValueError("phase_arch='fusion' requires inference_checkpoint from a trained fusion model. "
                         "An official DA .pth alone has no fusion weights.")
    if not tiled(settings) and settings.get('phase_mask_mode') == 'learned':
        raise ValueError("phase_mask_mode='learned' needs inference_checkpoint containing learned switches")
    if settings.get('depth_backend') in ('psf_lite', 'psf_corr', 'psf_dpt'):
        raise ValueError(f"{settings['depth_backend']} 无内置权重。请先训练并设置 inference_checkpoint 为保存的 epoch_*.pt。")
    config = dict(settings, checkpoint=None, strict_weight_load=strict)
    resolve_global(config, settings)
    validate_spatial(config)
    net = DepthModel(config).to(config['device']).eval()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(net.weight_load, indent=2, ensure_ascii=False), encoding='utf8')
    return net, config, 'pretrained'


if __name__ == '__main__':
    folder = Path(SETTINGS['output']) / 'real' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    net, config, _ = inference_model(SETTINGS, folder / 'weight_load.json')
    run_real(net, config, folder, SETTINGS['device'])
