"""Side-by-side comparisons on a common metric scale. Only previews are resampled."""
from functools import lru_cache
from numbers import Integral
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont


LABELS = dict(A='Tiles', B='Global correction', C='Overlap bias',
              D='Phase boundaries', E='Phase + ordering')
INK, MUTED, EXCLUDED = '#14243a', '#435a72', (135, 139, 148)
_T = np.linspace(0., 1., 256)
DEPTH = np.rint(np.column_stack((_T, np.sqrt(_T), 1.-_T))*255).astype('uint8')
GRAY = np.repeat(np.arange(256, dtype='uint8')[:,None], 3, axis=1)
ERROR = matplotlib.colormaps['inferno'](_T, bytes=True)[:, :3]


@lru_cache(maxsize=32)
def _font(px, bold):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts'/'ttf'/name), px)


def _text(draw, x, y, text, width, size, *, bold=False, ink=INK, anchor='lm'):
    font = _font(size, bold)
    while font.getlength(text) > width and size > 7:
        size -= 1
        font = _font(size, bold)
    draw.text((x, y), text, font=font, fill=ink, anchor=anchor)


def _seams(plan):
    return tuple([(a+b+tile)/2 for a, b in zip(starts, starts[1:])]
                 for starts, tile in zip((plan['starts_y'],plan['starts_x']), plan['tile_hw']))


def zoom_rect(hw, plan, cfg):
    """Zero-based y, x, height, width. The default is independent of all predictions and GT."""
    if cfg.get('zoom_hw') is None:
        return None
    shape, origin = cfg['zoom_hw'], cfg.get('zoom_origin_yx')
    for name, v, minimum in [('zoom_hw', shape, 1), ('zoom_origin_yx', origin, 0)]:
        if v is not None and (not isinstance(v, (tuple, list)) or len(v) != 2 or
                              any(type(a) is bool or not isinstance(a, Integral) or a < minimum for a in v)):
            raise ValueError(f'{name} must have two integers >= {minimum}, got {v!r}')
    shape = tuple(int(min(n, s)) for n, s in zip(hw, shape))
    if origin is None:
        def start(n, size, edges):
            center = min(edges, key=lambda v:abs(v-n/2), default=n/2)
            return max(0, min(n-size, round(center-size/2)))
        origin = tuple(start(*a) for a in zip(hw, shape, _seams(plan)))
    if any(pos+s > n for pos,s,n in zip(origin,shape,hw)):
        raise ValueError(f'zoom_origin_yx={origin}, zoom_hw={shape} exceeds ROI {hw}')
    return int(origin[0]), int(origin[1]), *shape


def _range(plane, valid, percent):
    # Estimate display limits on a bounded subsample, shared by overview and zoom.
    step = max(1, int(np.ceil(np.sqrt(plane.size / 500_000))))
    values = plane[::step, ::step][valid[::step, ::step]]
    if not len(values):
        return 0., 1.
    a,b = np.percentile(values, (percent, 100-percent))
    if b <= a:
        a, b = values.min(), values.max()
    return (float(a), float(b)) if b > a else (float(a)-.5, float(a)+.5)


def _render(a, size, limits, lut, valid=None, subtract=None):
    """Mask-weighted area reduction. Take absolute differences before reducing error."""
    def reduce(v):
        mode = Image.Resampling.BOX if size[0] < v.shape[1] else Image.Resampling.NEAREST
        return np.asarray(Image.fromarray(v).resize(size, mode))
    if subtract is not None:
        a = np.subtract(a, subtract, dtype=np.float32)
        np.abs(a, out=a)
    denom = None
    if valid is not None and not valid.all():
        a = np.where(valid, a, np.float32(0))
        denom = reduce(valid.astype(np.float32))
    a = reduce(np.asarray(a, dtype=np.float32))
    if denom is not None:
        a = a / np.maximum(denom, 1e-9)
    lo, hi = limits
    level = np.rint(np.clip((a-lo)/(hi-lo),0,1)*255).astype('uint8')
    out = lut[level]
    if denom is not None:
        out[denom < .5] = EXCLUDED
    return Image.fromarray(out)


def _locator(y, valid, dims, limits, plan, rect):
    h,w = y.shape
    scale = min(dims[0]/w, dims[1]/h)
    ww,hh = max(1, round(w*scale)), max(1, round(h*scale))
    img = _render(y, (ww, hh), limits, GRAY, valid)
    draw = ImageDraw.Draw(img)
    rows, cols = _seams(plan)
    for yy in rows:
        draw.line((0, yy*hh/h, ww, yy*hh/h), fill='#60e4ec', width=1)
    for xx in cols:
        draw.line((xx*ww/w, 0, xx*ww/w, hh), fill='#60e4ec', width=1)
    if rect:
        r,c,rh,cw = rect
        box = (round(c*ww/w), round(r*hh/h), round((c+cw)*ww/w)-1, round((r+rh)*hh/h)-1)
        box = (box[0],box[1],max(box[0],box[2]),max(box[1],box[3]))
        draw.rectangle(box, outline='black', width=4)
        draw.rectangle(box, outline='#ffdf38', width=2)
    if (ww,hh) == dims:
        return img
    background = Image.new('RGB', dims, '#e7ecf1')
    background.paste(img, ((dims[0]-ww)//2, (dims[1]-hh)//2))
    return background


def _header(draw, canvas, title, note, limits, errors, pad):
    width = canvas.width
    left = width//2
    _text(draw, pad, 26, title, left-2*pad, 23, bold=True)
    _text(draw, pad, 56, note, left-2*pad, 14, ink=MUTED)
    _text(draw, left, 14, 'Absolute error (m)' if errors else 'Metric depth (m)', 200, 13, bold=True)
    _text(draw, width-pad, 14, 'Gray = excluded', 160, 12, ink=MUTED, anchor='rm')
    bar_w = width-left-pad
    ramp = ERROR if errors else DEPTH
    canvas.paste(Image.fromarray(ramp[None]).resize((bar_w, 15)), (left,27))
    for i,t in enumerate(np.linspace(0.,1.,6)):
        x = left + round(t*(bar_w-1))
        draw.line((x,42,x,46),fill=MUTED)
        _text(draw, x, 58, f'{limits[0]+(limits[1]-limits[0])*t:.3g}', bar_w//5-4, 13,
              anchor='lm' if i==0 else 'rm' if i==5 else 'mm')


def write_panels(folder, frame, predictions, phase, plan, c, metrics=None):
    """Save comparison.png, optional native zoom.png and simulated error.png."""
    root = Path(folder)
    root.mkdir(parents=True,exist_ok=True)
    y, ok = frame['y'], frame['measurement_valid']
    gt, valid = frame.get('gt'), frame.get('valid')
    h,w = y.shape
    rect = zoom_rect((h,w),plan,c)
    limits = (float(c['depth_min']),float(c['depth_max']))
    error = (0.,float(c['error_max_m']))
    if not np.isfinite(limits + error).all() or limits[0]>=limits[1] or not error[1]>0:
        raise ValueError('Need finite depth_min < depth_max and error_max_m > 0')
    pw = c['preview_width']
    if type(pw) is not int or pw < 1:
        raise ValueError('preview_width must be a positive integer')
    gray, relative = _range(y, ok, 1), _range(phase, ok, 5)

    def make(file, *, errors=False, zoom=False):
        r,x,hh,ww = rect if zoom else (0,0,h,w)
        roi = np.s_[r:r+hh, x:x+ww]
        if zoom:
            scale = max(1, 290//max(ww,hh))
        else:
            scale = pw / max(ww,hh/1.5)
        iw,ih = max(1,round(ww*scale)), max(1,round(hh*scale))
        cell, pad, gap = max(iw, 282), 22, 14
        height = ih + 56
        canvas = Image.new('RGB',(2*pad+3*cell+2*gap, 89+height*(2 if errors else 3)), '#f6f8fb')
        draw = ImageDraw.Draw(canvas)
        title = 'Absolute error' if errors else 'Native crop' if zoom else 'Phase-guided tiles'
        note = (f'ROI y={r}, x={x}   /   {ww} x {hh} px   /   {scale}x' if zoom
                else f'{w} x {h} px   /   ' + ('Simulation' if gt is not None else 'Real measurement'))
        _header(draw, canvas, title, note, error if errors else limits, errors, pad)

        def cell_image(index, image, title, caption):
            row, col = divmod(index, 3)
            left, top = pad+col*(cell+gap), 77+row*height
            _text(draw,left,top+9,title,cell,16,bold=True)
            _text(draw,left,top+29,caption,cell,13,ink=MUTED)
            canvas.paste(image,(left+(cell-iw)//2,top+42))

        size = iw, ih
        if not errors:
            cell_image(0, _render(y[roi],size,gray,GRAY,ok[roi]), 'Measurement', 'Linear signal  /  P1 to P99 display')
            cell_image(1, _render(phase[roi],size,relative,GRAY,ok[roi]), 'Phase guide',
                       'Relative only  /  dark near, bright far')
            if gt is not None:
                cell_image(2, _render(gt[roi],size,limits,DEPTH,valid[roi]), 'Ground truth', 'Valid depth in metres')
            else:
                change = _render(predictions['E'][roi],size,error,GRAY,ok[roi],predictions['A'][roi])
                cell_image(2,change,'Change from Tiles  /  |E - A|',f'Black 0 m, white >= {error[1]:g} m  /  no GT')
        for i,(key,label) in enumerate(LABELS.items()):
            z = predictions[key][roi]
            info = (metrics or {}).get(key, {})
            caption = 'Depth (m)' if not errors else 'Absolute residual (m)'
            if info.get('mae_m') is not None:
                caption = f"Frame MAE {info['mae_m']:.3f} m    /    within 3%  {info['accuracy_3pct']:.1%}"
            panel = (_render(z,size,error,ERROR,valid[roi],gt[roi]) if errors
                     else _render(z,size,limits,DEPTH,ok[roi]))
            cell_image(i if errors else i+3,panel,key+'    '+label,caption)
        cell_image(5 if errors else 8, _locator(y,ok,size,gray,plan,rect),
                   'Tile overlap midlines', 'Cyan grid  /  yellow crop' if rect else 'Cyan grid')
        canvas.save(root/file, compress_level=2)
        canvas.close()

    make('comparison.png')
    if gt is not None:
        make('error.png', errors=True)
    if rect:
        make('zoom.png', zoom=True)
    return rect
