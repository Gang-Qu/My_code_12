"""Evaluate one registered GT/prediction pair under a folder of binary masks."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile

from data import image_files, read_array
from metrics import RELATIVE_ERROR_LIMIT
from outputs import read_test_panels
from settings import SETTINGS


# 在这里填写路径和参数，然后直接运行本文件。相对路径以运行时工作目录为准。
CONFIG = dict(
    mask_dir="data/scene01/masks",
    test_png="output/run/test/epoch001/0000_scene01.png",  # 指定一帧测试拼图
    output="output/mask_eval",
    depth_min=SETTINGS["depth_min"], depth_max=SETTINGS["depth_max"],  # 与生成测试图的范围保持一致
    preview_error_max_m=0.10,  # 8 位误差 PNG 的白色上限，单位米
)


def depth_image(path):
    raw = read_array(path)
    if raw.ndim != 2 or raw.dtype.kind not in 'uif':
        raise ValueError(f'{path}: 深度必须是单通道数值图像，实际为 {raw.shape}, {raw.dtype}')
    return raw


def resize_gt(raw, shape):
    if raw.shape == shape:
        return raw
    h, w = shape
    # Resample indices so even float64 or 16-bit depth retains its stored values.
    row_index = Image.fromarray(np.arange(raw.shape[0], dtype=np.int32)[:, None])
    col_index = Image.fromarray(np.arange(raw.shape[1], dtype=np.int32)[None, :])
    rows = np.asarray(row_index.resize((1, h), Image.Resampling.NEAREST)).ravel()
    cols = np.asarray(col_index.resize((w, 1), Image.Resampling.NEAREST)).ravel()
    return raw[np.ix_(rows, cols)]


def align_gt(raw, shape, geometry_npz):
    if not geometry_npz:
        return resize_gt(raw, shape)
    with np.load(geometry_npz, allow_pickle=False) as f:
        g = json.loads(f['geometry_json'].item())
    if list(raw.shape) != g['source_hw'] or list(shape) != g['hw']:
        raise ValueError('几何记录中的原图/裁剪尺寸与本次 GT/重建图不符')
    resized = resize_gt(raw, tuple(g['resized_hw']))
    y, x = g['crop_origin_yx']
    if y < 0 or x < 0 or y + shape[0] > resized.shape[0] or x + shape[1] > resized.shape[1]:
        raise ValueError('几何记录的裁剪区域超出缩放后 GT 的范围')
    return resized[y:y+shape[0], x:x+shape[1]]


def resized_mask(path, shape):
    raw = read_array(path)
    if raw.ndim == 2:
        selected = raw > 0
    elif raw.ndim == 3 and raw.shape[-1] in (3, 4):
        selected = (raw[..., :3] > 0).any(axis=-1)
        if raw.shape[-1] == 4:
            selected &= raw[..., 3] > 0
    else:
        raise ValueError(f'{path}: 无法解析 mask 形状 {raw.shape}')
    mask = Image.fromarray(selected).resize(shape[::-1], Image.Resampling.NEAREST)
    return np.asarray(mask)


def gray8(values, valid, low, high):
    """Map a metric interval to 32..255, reserving black for the background."""
    image = np.zeros(values.shape, dtype=np.uint8)
    scaled = (np.clip(values[valid], low, high) - low) / (high - low)
    image[valid] = np.rint(32 + 223 * scaled).astype(np.uint8)
    return image


def error_totals(pred, gt, selected):
    p, g = pred[selected], gt[selected]
    if not np.isfinite(p).all():
        raise ValueError('mask 有效真值区域内存在非有限预测，请核查深度文件')
    error = np.abs(p - g)
    # Allow only floating-point roundoff at the inclusive 3% boundary.
    limit = RELATIVE_ERROR_LIMIT * g + 4 * np.spacing(g)
    return np.array([g.size, error.sum(), np.dot(error, error), (error <= limit).sum()], np.float64)


def summarize(totals):
    n, absolute, squared, hits = totals
    return dict(valid_pixels=int(n), within_3pct_pixels=int(hits),
                mae_m=absolute/n if n else None, rmse_m=np.sqrt(squared/n) if n else None,
                accuracy_3pct=hits/n if n else None)


def evaluate_masks(mask_dir, gt_file, pred_file, output, *, gt_scale=1., pred_scale=None,
                   pred_offset=0., depth_min=.5, depth_max=5., geometry_npz=None, preview_error_max_m=.10):
    pred_raw = depth_image(pred_file)
    if pred_scale is None:
        if pred_raw.dtype.kind != 'f':
            raise ValueError('整数预测需要在 CONFIG 中设置 pred_scale；若编码为毫米，请填 0.001')
        pred_scale = 1.
    if not np.isfinite([pred_scale, gt_scale, pred_offset, depth_min, depth_max]).all() or not (
        min(pred_scale, gt_scale) > 0 and 0 <= depth_min < depth_max
    ):
        raise ValueError('请检查深度换算比例、偏移和有效范围')
    if not np.isfinite(preview_error_max_m) or preview_error_max_m <= 0:
        raise ValueError("preview_error_max_m 必须为正的有限米数")
    masks = image_files(mask_dir)
    gt_raw = align_gt(depth_image(gt_file), pred_raw.shape, geometry_npz)
    gt = gt_raw.astype(np.float64) * gt_scale
    pred = pred_raw.astype(np.float64) * pred_scale + pred_offset
    previews = (gray8(gt, np.isfinite(gt) & (gt > 0), depth_min, depth_max),
                gray8(pred, np.isfinite(pred) & (pred > 0), depth_min, depth_max))
    source = dict(gt_file=str(gt_file), pred_file=str(pred_file), mask_dir=str(mask_dir),
                  geometry_npz=str(geometry_npz) if geometry_npz else None,
                  gt_scale=gt_scale, pred_scale=pred_scale, pred_offset_m=pred_offset)
    return evaluate_arrays(masks, output, gt_raw, pred_raw, gt, pred, previews, depth_min,
                           depth_max, preview_error_max_m, source)


def save_mask_views(folder, mask, previews):
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(folder / 'mask.png')
    for name, panel in zip(('gt', 'prediction'), previews):
        selection = mask[..., None] if panel.ndim == 3 else mask
        Image.fromarray(np.where(selection, panel, np.uint8(0))).save(folder / f'{name}_masked.png')


def evaluate_arrays(masks, output, gt_raw, pred_raw, gt, pred, previews, depth_min,
                    depth_max, preview_error_max_m, source):
    valid = np.isfinite(gt) & (gt > 0) & (gt >= depth_min) & (gt <= depth_max)
    union = np.zeros_like(valid)
    pooled = np.zeros(4)
    rows = []
    output = Path(output)
    for path in masks:
        mask = resized_mask(path, pred.shape)
        union |= mask
        selected = mask & valid
        totals = error_totals(pred, gt, selected)
        pooled += totals
        rows.append(dict(mask=path.name, covered_pixels=int(mask.sum()), **summarize(totals)))
        folder = output / path.name
        save_mask_views(folder, mask, previews)
        for name, raw in [('gt', gt_raw), ('prediction', pred_raw)]:
            tifffile.imwrite(folder / f'{name}_masked.tiff', np.where(mask, raw, 0))
        errors = np.full(pred.shape, np.nan, dtype=np.float32)
        errors[selected] = np.abs(pred[selected] - gt[selected])
        Image.fromarray(gray8(errors, selected, 0., preview_error_max_m)).save(folder / 'abs_error.png')
        tifffile.imwrite(folder / 'abs_error_m.tiff', errors)

    used = [row for row in rows if row['valid_pixels']]
    mean = {key: float(np.mean([row[key] for row in used])) if used else None
            for key in ('mae_m', 'rmse_m', 'accuracy_3pct')}
    result = dict(**source,
                  depth_range_m=[depth_min, depth_max], shape_hw=list(pred.shape),
                  preview_error_max_m=preview_error_max_m,
                  gt_dtype=str(gt_raw.dtype), pred_dtype=str(pred_raw.dtype),
                  relative_error_limit=RELATIVE_ERROR_LIMIT, per_mask=rows,
                  mean_over_masks=dict(nonempty_masks=len(used), **mean),
                  pooled_with_repeats=summarize(pooled),
                  union_unique_pixels=summarize(error_totals(pred, gt, union & valid)))
    (output / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return result


def evaluate_test_png(mask_dir, test_png, output, *, depth_min=.5, depth_max=5., preview_error_max_m=.10):
    path = Path(test_png)
    gt_view, pred_view = read_test_panels(path)
    views = (gt_view, pred_view)
    shape = gt_view.shape[:2]
    masks = image_files(mask_dir)
    npz = path.with_suffix('.npz')
    folder = Path(output) / path.stem
    source = dict(test_png=str(path), mask_dir=str(mask_dir), metric_source=None)
    if not npz.is_file():
        folder = folder / 'png_only'
        for m in masks:
            save_mask_views(folder / m.name, resized_mask(m, shape), views)
        result = dict(**source, shape_hw=list(shape), status='仅导出示意图：缺少同名米制 NPZ')
        (folder / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
        return result
    with np.load(npz, allow_pickle=False) as f:
        gt, pred = f['gt_m'], f['depth_m']
    if gt.shape != shape or pred.shape != shape:
        raise ValueError(f'{npz}: GT {gt.shape}、重建 {pred.shape} 与 PNG 面板 {shape} 应逐像素对应')
    if not np.isfinite([depth_min, depth_max, preview_error_max_m]).all() or not (
        0 <= depth_min < depth_max and preview_error_max_m > 0
    ):
        raise ValueError('请检查真值有效深度范围和误差图上限')
    source['metric_source'] = str(npz)
    return evaluate_arrays(masks, folder, gt, pred, gt.astype(np.float64), pred.astype(np.float64),
                           views, depth_min, depth_max, preview_error_max_m, source)


if __name__ == '__main__':
    result = evaluate_test_png(**CONFIG)
    if result['metric_source']:
        print(json.dumps(result['union_unique_pixels'], ensure_ascii=False))
    else:
        print(result['status'])
    print(Path(CONFIG['output']) / Path(CONFIG['test_png']).stem)
