"""Compare per-object depth medians on the training resize and center-crop grid."""
import colorsys
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data import EXT, center_region, measurement, resize_measurement
from evaluate_masks import depth_image, resize_gt, resized_mask
from outputs import PREVIEW_TOP, read_test_panels
from settings import SETTINGS


# 在此修改参数后直接运行 python mask_medians.py。尺寸和深度单位优先读该轮 metrics.json。
CONFIG = dict(
    test_input='output/run/test/epoch001',  # 整轮目录，或一帧 PNG / NPZ / *_depth_m.tiff
    mask_root='data/masks',                # 例：data/masks/007/{1,2,10}.png
    mask_group_by='source',                # 'source' 对应原图名；'test_index' 对应测试输出序号
    gt_input=None,                         # 原始全视场真值目录或单帧文件；None 读取 val_depth
    measurement_input=None,                # 原始全视场灰度图目录或单帧文件；None 尝试 val_y
    output='output/mask_medians',
    pred_tiff_scale=1.0,                   # 米制 TIFF 用 1，以毫米编码的整数 TIFF 用 0.001
    source_hw=None,                        # 缺少几何记录与原灰度图时，可显式填写原图 [H,W]
)


def numeric_key(stem):
    return str(int(stem)) if stem.isdecimal() else stem


def match_path(folder, stem, *, directories=False):
    folder = Path(folder)
    if not folder.is_dir():
        return None
    matches = [p for p in folder.iterdir() if
               (p.is_dir() if directories else p.is_file() and p.suffix.lower() in EXT)
               and numeric_key(p.name if directories else p.stem) == numeric_key(stem)]
    if len(matches) > 1:
        raise ValueError(f'{folder}: ambiguous matches for {stem}: {matches}')
    return next(iter(matches), None)


def numbered_masks(root, key, single):
    group = match_path(root, key, directories=True)
    if group is None and not single:
        mask = match_path(root, key)
        if mask:
            return [mask]
    folder = group or root
    paths = ([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT
              and p.stem.isdecimal()] if group or single else [])
    if not paths:
        raise ValueError(f'{root}: no numeric masks for frame {key}')
    if len({int(p.stem) for p in paths}) != len(paths):
        raise ValueError(f'{folder}: duplicate numeric mask IDs')
    return sorted(paths, key=lambda p: int(p.stem))


def original(input_path, default, stem, single):
    path = Path(input_path or default)
    if path.is_file():
        if not single:
            raise ValueError(f'{path}: select one test frame when supplying a single source file')
        return path
    return match_path(path, stem)


def test_arrays(base, c, tiff_scale):
    archive = base.with_name(base.name + '.npz')
    if archive.is_file():
        with np.load(archive, allow_pickle=False) as f:
            return (f['depth_m'], f['measurement'], json.loads(f['geometry_json'].item()),
                    f['gt_m'] > 0 if 'gt_m' in f else None, str(archive), False)
    png = base.with_name(base.name + '.png')
    gray = None
    if png.is_file():
        _, panel = read_test_panels(png)
        h, w = panel.shape[:2]
        with Image.open(png) as im:
            gray = np.asarray(im.crop((0, PREVIEW_TOP, w, PREVIEW_TOP+h)).convert('L')) / np.float32(255)
    for ext in ('.tiff', '.tif'):
        path = base.with_name(base.name + '_depth_m' + ext)
        if path.is_file():
            return depth_image(path).astype(np.float32) * tiff_scale, gray, {}, None, str(path), False
    if gray is None:
        raise FileNotFoundError(f'{base}: missing prediction NPZ, depth TIFF and test PNG')
    # In outputs.preview the red channel encodes displayed depth linearly and clips at the endpoints.
    pred = c['depth_min'] + panel[..., 0].astype(np.float32) * ((c['depth_max']-c['depth_min']) / 255)
    return pred, gray, {}, None, str(png), True


def axis_map(old_len, old_start, old_size, new_len, new_slice):
    # Use the same nearest-neighbour convention as the GT resize, including half-pixel ties.
    indices = np.arange(old_len, dtype=np.int32)[:, None]
    mapped = resize_gt(indices, (new_len, 1))[new_slice, 0] - old_start
    return mapped.clip(0, old_size-1), (mapped >= 0) & (mapped < old_size)


def median_point(values, selected):
    flat = np.flatnonzero(selected)
    if not flat.size:
        return None
    samples = values.ravel()[flat]
    # Average the two central values in float64, even for float32 metric images.
    mid = len(samples) // 2
    order = [(len(samples)-1)//2, mid]
    partitioned = np.partition(samples, order)
    lo, hi = partitioned[order]
    median = (float(lo) + float(hi)) / 2
    # Points at either middle value are equally near the median. Choose the one
    # nearest to the valid region's centroid, then the first in row-major order.
    width = values.shape[1]
    candidates = flat[(samples == lo) | (samples == hi)]
    ys, xs = np.divmod(candidates, width)
    cy = (flat // width).mean()
    cx = (flat % width).mean()
    idx = np.argmin((ys-cy)**2 + (xs-cx)**2)
    point = [int(ys[idx]), int(xs[idx])]
    return dict(median_m=median, point_yx=point, point_depth_m=float(values[tuple(point)]))


def depth_panel(values, valid, low, high):
    h, w = values.shape
    image = Image.new('RGB', (w, h))
    for i in range(0, h, 128):
        t = np.clip((values[i:i+128]-low)/(high-low), 0, 1)
        t = np.nan_to_num(t)
        colors = np.rint(np.stack((t, np.sqrt(t), 1-t), axis=-1)*255).astype(np.uint8)
        colors[~valid[i:i+128]] = 0
        image.paste(Image.fromarray(colors), (0, i))
    return image


def font_for(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def draw_point(panel, item, text, color, radius, font, circle):
    draw = ImageDraw.Draw(panel)
    y, x = item['point_yx']
    for ink, width in [('black', max(3, radius//2+2)), (color, max(1, radius//2))]:
        if circle:
            draw.ellipse((x-radius,y-radius,x+radius,y+radius), outline=ink, width=width)
        else:
            draw.line((x-radius,y,x+radius,y), fill=ink, width=width)
            draw.line((x,y-radius,x,y+radius), fill=ink, width=width)
    box = draw.textbbox((0, 0), text, font=font, stroke_width=1)
    left = max(0, min(x+radius+2, panel.width-box[2]-1))
    top = max(0, min(y-radius, panel.height-box[3]-1))
    draw.text((left, top), text, font=font, fill='white', stroke_width=1, stroke_fill='black')


def save_strip(path, panels, titles, rows, font, line_height):
    w, h = panels[0].size
    labels = [f"#{r['mask_id']}  pred {r['prediction']['median_m']:.4f} m   "
              f"GT {r['gt']['median_m']:.4f} m   delta {r['median_delta_m']:+.4f} m   "
              f"pixels {r['compared_pixels']}/{r['mask_pixels']}"
              if r['compared_pixels'] else f"#{r['mask_id']}  no comparable pixels" for r in rows]
    width = max(w*len(panels), max((font.getbbox(s)[2] for s in labels), default=0)+12)
    canvas = Image.new('RGB', (width, h+line_height*(1+len(labels))), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (panel, title) in enumerate(zip(panels, titles)):
        draw.text((i*w+3, 0), title, fill='black', font=font)
        canvas.paste(panel, (i*w, line_height))
    for i, text in enumerate(labels):
        draw.text((5, h+line_height*(1+i)), text, fill='black', font=font)
    canvas.save(path)


def compare_frame(base, source_stem, masks, c, options, single):
    pred, test_gray, saved, test_valid, metric_file, estimated = test_arrays(base, c, options['pred_tiff_scale'])
    gt_path = original(options['gt_input'], c['val_depth'], source_stem, single)
    if gt_path is None:
        raise FileNotFoundError(f'{source_stem}: set gt_input to the original full-field depth file or directory')
    gray_path = original(options['measurement_input'], c['val_y'], source_stem, single)
    if options['measurement_input'] and gray_path is None:
        raise FileNotFoundError(f'{source_stem}: no matching original in measurement_input')
    raw_gray, gray_valid = measurement(gray_path, c) if gray_path else (None, None)
    if raw_gray is None and test_gray is None:
        raise ValueError(f'{base}: set measurement_input to provide the gray panel for this depth TIFF')
    source_hw = saved.get('source_hw') or (list(raw_gray.shape) if gray_path else options['source_hw'])
    if source_hw is None and c.get('resize_before_inference_crop') and c.get('expected_hw'):
        # Both analysis and test map the full field to this same known grid.
        test_grid = c['expected_hw']
    elif source_hw is None:
        raise ValueError(f'{base}: set source_hw or measurement_input to recover the test field of view')
    else:
        test_grid = source_hw
    if gray_path and tuple(source_hw) != raw_gray.shape:
        raise ValueError(f'{gray_path}: source resolution differs from saved geometry {source_hw}')
    grid = tuple(c.get('expected_hw') or source_hw)
    region, target = center_region(source_hw or grid, grid, c)
    if source_hw is None:
        target['source_hw'] = None
    if saved:
        test_grid = saved['resized_hw']
        old_origin = saved['crop_origin_yx']
        old_hw = tuple(saved['hw'])
    else:
        if c.get('resize_before_inference_crop') and c.get('expected_hw'):
            test_grid = c['expected_hw']
        _, inferred = center_region(test_grid, test_grid, c)
        old_origin, old_hw = inferred['crop_origin_yx'], tuple(inferred['hw'])
    if (pred.shape != old_hw or (test_gray is not None and test_gray.shape != old_hw) or
            (test_valid is not None and test_valid.shape != old_hw) or
            any(s < 0 or s+n > full for s,n,full in zip(old_origin,old_hw,test_grid))):
        raise ValueError(f'{base}: depth/gray dimensions or crop inconsistent with saved test geometry')
    maps = [axis_map(*args) for args in zip(test_grid, old_origin, old_hw, grid, region)]
    source_axes = ([axis_map(n, 0, n, length, part)[0] for n, length, part in zip(source_hw, grid, region)]
                   if source_hw is not None else None)
    index = np.ix_(maps[0][0], maps[1][0])
    coverage = maps[0][1][:, None] & maps[1][1][None, :]
    pred = pred[index]
    if gray_path:
        gray, gray_valid = resize_measurement(raw_gray, gray_valid, grid)
        gray, gray_valid = gray[region], gray_valid[region]
    else:
        gray = np.where(coverage, test_gray[index], 0)
        gray_valid = coverage
    gt = resize_gt(depth_image(gt_path), grid)[region].astype(np.float64) * c['depth_scale']
    low, high = c['depth_min'], c['depth_max']
    valid_gt = np.isfinite(gt) & (gt > 0) & (gt >= low) & (gt <= high)
    common = coverage & np.isfinite(pred) & valid_gt & gray_valid
    if test_valid is not None:
        common &= test_valid[index]
    if estimated:
        # Endpoint colors may represent depths beyond the displayed limits.
        endpoints = (pred <= low + (high-low)/510) | (pred >= high - (high-low)/510)
    gray_panel = Image.fromarray(np.rint(np.clip(gray,0,1)*255).astype(np.uint8)).convert('RGB')
    pred_panel = depth_panel(pred, coverage & np.isfinite(pred), low, high)
    gt_panel = depth_panel(gt, valid_gt, low, high)
    panels = [gray_panel, pred_panel, gt_panel]
    rows = []
    width = max(1, min(gt.shape)//800)
    kernel = np.ones((2*width+1, 2*width+1), np.uint8)
    font_size = max(13, min(44, gt.shape[1]//85))
    font = font_for(font_size)
    for i, mask_path in enumerate(masks):
        mask = resized_mask(mask_path, grid)[region]
        eroded = cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        edge = Image.fromarray(mask & (eroded == 0))
        color = tuple(round(255*v) for v in colorsys.hsv_to_rgb((0.13+i*0.618034)%1, .85, 1))
        for panel in panels:
            panel.paste(color, (0,0,panel.width,panel.height), edge)
        selected = mask & common
        p, g = median_point(pred, selected), median_point(gt, selected)
        n = int(mask.sum())
        covered = int(np.count_nonzero(mask & coverage))
        row = dict(mask_id=mask_path.stem, mask_file=str(mask_path), color_rgb=color, mask_pixels=n,
                   covered_pixels=covered, coverage_fraction=covered/n if n else None,
                   compared_pixels=int(selected.sum()), prediction=p, gt=g,
                   median_delta_m=None, abs_median_delta_m=None, relative_median_error_pct=None)
        if p:
            delta = p['median_m'] - g['median_m']
            row.update(median_delta_m=delta, abs_median_delta_m=abs(delta),
                       relative_median_error_pct=100*abs(delta)/g['median_m'])
            for point in (p, g):
                y, x = point['point_yx']
                point['point_resized_yx'] = [y + region[0].start, x + region[1].start]
                if source_axes is not None:
                    point['point_source_yx'] = [int(source_axes[0][y]), int(source_axes[1][x])]
            y, x = p['point_yx']
            p['point_test_yx'] = [int(maps[0][0][y]), int(maps[1][0][x])]
        if estimated:
            row['png_endpoint_pixels'] = int(np.count_nonzero(selected & endpoints))
        rows.append(row)
    for row in rows:
        if not row['compared_pixels']:
            continue
        for field, panel, circle in [('prediction',pred_panel,False), ('gt',gt_panel,True)]:
            item = row[field]
            text = f"#{row['mask_id']} {item['median_m']:.3f}m"
            draw_point(panel, item, text, row['color_rgb'], max(3,font_size//3), font, circle)
            # The depth panels and footer carry the labels. Keep the gray overlay legible.
            draw_point(gray_panel, item, '', row['color_rgb'], max(3,font_size//3), font, circle)
    out = Path(options['output']) / base.name
    out.mkdir(parents=True, exist_ok=True)
    titles = ['Gray (+ pred, o GT)', 'Prediction (+)' + ('  PNG estimate' if estimated else ''), 'Ground truth (o)']
    for name, start in [('prediction_gt.png',1), ('gray_prediction_gt.png',0)]:
        save_strip(out/name, panels[start:], titles[start:], rows, font, font_size+10)
    result = dict(frame=source_stem, prediction_source=metric_file, prediction_is_png_estimate=estimated,
                  gt_source=str(gt_path), depth_scale=c['depth_scale'], depth_range_m=[low,high],
                  expected_hw=c.get('expected_hw'), center_crop_hw=c.get('center_crop_hw'),
                  geometry=target, test_resized_hw=list(test_grid), test_crop_origin_yx=list(old_origin),
                  test_hw=list(old_hw), coordinate_system='zero-based [row, column] within analysis crop',
                  masks=rows)
    (out/'medians.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')
    return out


def frame_base(path):
    if path.suffix.lower() in ('.png', '.npz'):
        return path.with_suffix('')
    if path.suffix.lower() in ('.tiff', '.tif') and path.stem.endswith('_depth_m'):
        return path.with_name(path.stem[:-len('_depth_m')])
    return None


def run(options):
    src = Path(options['test_input'])
    single = src.is_file()
    if single:
        base = frame_base(src)
        if base is None:
            raise ValueError('test_input must be a test PNG, NPZ, *_depth_m.tiff or epoch directory')
        frames = [base]
    else:
        if not src.is_dir():
            raise FileNotFoundError(src)
        frames = sorted({base for p in src.iterdir() if p.is_file() and re.match(r'^\d+_',p.stem)
                         and (base := frame_base(p)) is not None})
    if not frames:
        raise ValueError(f'{src}: no test frames')
    metrics = frames[0].parent/'metrics.json'
    c = dict(SETTINGS)
    if metrics.is_file():
        c.update(json.loads(metrics.read_text(encoding='utf8'))['evaluation']['config'])
    if not (0 <= c['depth_min'] < c['depth_max'] and np.isfinite(c['depth_max'])
            and np.isfinite(c['depth_scale']) and c['depth_scale'] > 0):
        raise ValueError('Check depth_min, depth_max and depth_scale in the test configuration')
    if options['mask_group_by'] not in ('source','test_index'):
        raise ValueError("mask_group_by must be 'source' or 'test_index'")
    if not np.isfinite(options['pred_tiff_scale']) or options['pred_tiff_scale'] <= 0:
        raise ValueError('pred_tiff_scale must be positive')
    for base in frames:
        index, sep, stem = base.name.partition('_')
        if not sep or not index.isdecimal():
            stem = base.name
        key = stem if options['mask_group_by']=='source' else index
        paths = numbered_masks(Path(options['mask_root']), key, single)
        print(compare_frame(base, stem, paths, c, options, single), flush=True)


if __name__ == '__main__':
    run(CONFIG)
