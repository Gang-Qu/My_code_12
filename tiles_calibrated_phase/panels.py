"""Five Phase calibration comparisons, aligned to one unaltered input ROI."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

_PARENT = str(Path(__file__).resolve().parents[1])
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
from phase_guided_tiles.panels import (
    DEPTH, ERROR, GRAY, MUTED, _header, _locator, _range, _render, _text, zoom_rect,
)


LABELS = dict(A='Raw Phase  /  base', B='Raw Tiles  /  reference only',
              C='Phase  /  positive affine', D='Phase  /  global monotone',
              E='Phase  /  smooth local calibration')


def write_panels(folder, frame, predictions, plan, c, metrics=None):
    """Save comparison.png, optional zoom.png and simulation-only error.png.

    A and B occupy the row directly above the three calibrated Phase outputs.
    Return zero-based (y, x, height, width) of the crop, or None if disabled.
    """
    y, ok = frame['y'], frame['measurement_valid']
    gt, valid = frame.get('gt'), frame.get('valid')
    if set(predictions) != set(LABELS) or any(z.shape != y.shape for z in predictions.values()):
        raise ValueError('Need five depth maps A..E on the same native measurement ROI')
    h, w = y.shape
    rect = zoom_rect((h, w), plan, c)
    depth_scale = (float(c['depth_min']), float(c['depth_max']))
    residual_scale = (0., float(c['error_max_m']))
    if (not np.isfinite(depth_scale + residual_scale).all()
            or depth_scale[0] >= depth_scale[1] or residual_scale[1] <= 0):
        raise ValueError('Need finite depth_min < depth_max and error_max_m > 0')
    pw = c['preview_width']
    if type(pw) is not int or pw < 1:
        raise ValueError('preview_width must be a positive integer')
    gray = _range(y, ok, 1)
    out = Path(folder)
    out.mkdir(exist_ok=True, parents=True)

    def plot(file, *, zoom=False, errors=False):
        r,x,hh,ww = rect if zoom else (0,0,h,w)
        roi = np.s_[r:r+hh, x:x+ww]
        scale = max(1, 290//max(ww,hh)) if zoom else pw/max(ww,hh/1.5)
        iw,ih = max(1,round(ww*scale)), max(1,round(hh*scale))
        size = iw, ih
        cell, pad, gap = max(iw, 282), 22, 14
        height = ih + 56
        canvas = Image.new('RGB',(2*pad+3*cell+2*gap, 89+height*(2 if errors else 3)), '#f6f8fb')
        draw = ImageDraw.Draw(canvas)
        title = ('Absolute depth error' if errors else
                 'Phase calibration  /  native crop' if zoom else 'Phase calibrated with Tiles')
        note = (f'ROI y={r}, x={x}   /   {ww} x {hh} px   /   {scale}x' if zoom
                else f'{w} x {h} px   /   ' + ('Simulation' if gt is not None else 'Real measurement'))
        _header(draw, canvas, title, note, residual_scale if errors else depth_scale, errors, pad)

        def place(index, image, name, caption):
            row,col = divmod(index, 3)
            left, top = pad+col*(cell+gap), 77+row*height
            _text(draw, left, top+9, name, cell, 16, bold=True)
            _text(draw, left, top+29, caption, cell, 13, ink=MUTED)
            canvas.paste(image,(left+(cell-iw)//2,top+42))

        def change(index, key, label):
            diff = _render(predictions[key][roi], size, residual_scale, GRAY,
                           ok[roi], predictions['A'][roi])
            place(index, diff, label, f'Black 0 m, white >= {residual_scale[1]:g} m  /  no GT used')

        if not errors:
            place(0, _render(y[roi],size,gray,GRAY,ok[roi]),
                  'Measurement', 'Linear signal  /  P1 to P99 display')
            if gt is not None:
                place(1, _render(gt[roi],size,depth_scale,DEPTH,valid[roi]),
                      'Ground truth', 'Valid depth in metres')
            else:
                change(1, 'B', 'Tiles vs. Phase  /  |B - A|')
            change(2, 'E', 'Change from Phase  /  |E - A|')

        offset = 0 if errors else 3
        for idx, (key,label) in zip((0,1,3,4,5), LABELS.items()):
            z = predictions[key][roi]
            if errors:
                image = _render(z, size, residual_scale, ERROR, valid[roi], gt[roi])
                caption = 'Absolute error (m)'
            else:
                image = _render(z, size, depth_scale, DEPTH, ok[roi])
                caption = 'Depth (m)'
            info = (metrics or {}).get(key, {})
            if gt is not None and info.get('mae_m') is not None:
                caption = f"Frame MAE {info['mae_m']:.3f} m"
                if info.get('accuracy_3pct') is not None:
                    caption += f"    /    within 3%  {info['accuracy_3pct']:.1%}"
            place(idx+offset, image, key+'    '+label, caption)
        place(2+offset, _locator(y, ok, size, gray, plan, rect),
              'Tile overlap midlines', 'Cyan grid  /  yellow crop' if rect else 'Cyan grid')
        canvas.save(out/file, compress_level=2)
        canvas.close()

    plot('comparison.png')
    if gt is not None:
        plot('error.png', errors=True)
    if rect:
        plot('zoom.png', zoom=True)
    return rect
