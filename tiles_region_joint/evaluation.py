"""Native-pixel scores and bounded previews for the joint decoder and its controls."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import tifffile

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from phase_guided_tiles.panels import (
    DEPTH, ERROR, GRAY, MUTED, _header, _locator, _range, _render, _text,
)
from phase_guided_tiles.reports import Reporter


LABELS = dict(A='Local DA', B='Gray + local', C='Boundary / no graph',
              D='Uniform + graph', E='Boundary + graph')


def _edge_preview(edge, source_hw, size, step):
    """Sample cell centres on the ROI grid. A partial last cell is not stretched."""
    def axis(n, grid, pixels):
        pitch = step if grid == (n+step-1)//step else n/grid
        return np.minimum(((np.arange(pixels)+.5)*n/pixels/pitch).astype(int), grid-1)

    i, j = (axis(n, grid, p) for n, grid, p in zip(source_hw, edge.shape, size[::-1]))
    return Image.fromarray(GRAY[np.rint(255*edge[np.ix_(i, j)]).astype(np.uint8)])


def _panels(out, f, maps, plan, edge, scores, c, sim):
    y, measured = f['y'], f['measurement_valid']
    limits = (float(c['depth_min']), float(c['depth_max']))
    errors = (0., float(c['error_max_m']))
    gray = _range(y, measured, 1)
    h, w = y.shape
    scale = c['preview_width']/max(w, h/1.5)
    size = max(1, round(w*scale)), max(1, round(h*scale))
    width, height = max(size[0], 282), size[1]+56
    gap, pad = 14, 22
    if sim:
        gt = f['gt']
        valid = measured & f['valid'] & np.isfinite(gt) & (gt >= limits[0]) & (gt <= limits[1])

    def panel(is_error):
        rows = 2 if is_error else 3
        canvas = Image.new('RGB', (2*pad+3*width+2*gap, 89+rows*height), '#f6f8fb')
        draw = ImageDraw.Draw(canvas)
        title = 'Absolute depth error' if is_error else 'Tiles and global gray reconstruction'
        note = f"{w} x {h} px    /    " + ('Simulation' if sim else 'Real measurement, no GT')
        _header(draw, canvas, title, note, errors if is_error else limits, is_error, pad)

        def show(index, image, heading, caption):
            row, col = divmod(index, 3)
            x, top = pad+col*(width+gap), 77+row*height
            _text(draw, x, top+9, heading, width, 16, bold=True)
            _text(draw, x, top+29, caption, width, 13, ink=MUTED)
            canvas.paste(image, (x+(width-size[0])//2, top+42))

        if not is_error:
            show(0, _render(y, size, gray, GRAY, measured), 'Measurement',
                 'Linear signal   /   P1 to P99 display')
            show(1, _edge_preview(edge, y.shape, size, c['cell_px']), 'Predicted boundary probability',
                 'Cell grid   /   black 0, white 1')
            if sim:
                show(2, _render(gt, size, limits, DEPTH, valid), 'Ground truth',
                     f'{int(valid.sum()):,} valid depth pixels')
            else:
                change = _render(maps['E'], size, errors, GRAY, measured, maps['A'])
                show(2, change, 'Absolute change from local DA',
                     f'|E - A|   /   black 0 m, white >= {errors[1]:g} m')
        for i, key in enumerate('ABCDE', start=0 if is_error else 3):
            score = scores[key]
            if sim:
                caption = ('No valid ground truth' if score['mae_m'] is None else
                           f"MAE {score['mae_m']:.3f} m   /   within 3% {score['accuracy_3pct']:.1%}")
            else:
                seam = score['seam_excess_m']
                caption = 'No comparable seam pairs' if seam is None else f'Seam excess {seam:+.4f} m'
            image = (_render(maps[key], size, errors, ERROR, valid, gt) if is_error else
                     _render(maps[key], size, limits, DEPTH, measured))
            show(i, image, key+'    '+LABELS[key], caption)
        show(5 if is_error else 8, _locator(y, measured, size, gray, plan, None),
             'Tile layout', 'Cyan lines mark overlap midlines')
        canvas.save(out/('error.png' if is_error else 'comparison.png'), compress_level=2)
        canvas.close()

    panel(False)
    if sim:
        panel(True)


class Evaluation:
    """Use identical pixels and seam locations for all five predictions."""
    def __init__(self, folder, c, split):
        cfg = dict(preview_width=640, error_max_m=1., save_depth_tiff=False, cell_px=8,
                   depth_l1_weight=1., depth_edge_weight=0.)
        cfg.update(c)
        for name in ('cell_px', 'preview_width'):
            if type(cfg[name]) is not int or cfg[name] < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not 0 < cfg['error_max_m'] < np.inf:
            raise ValueError('error_max_m must be positive and finite')
        if not 0 < cfg['depth_min'] < cfg['depth_max'] < np.inf:
            raise ValueError('Require 0 < depth_min < depth_max in metres')
        self.c = cfg
        self.reporter = Reporter(folder, cfg, split)
        self.saved = False
        (Path(folder)/'methods.json').write_text(json.dumps(LABELS, indent=2), encoding='utf-8')

    def add(self, frame, predictions, plan, edge_prob, save=True):
        edge = np.asarray(edge_prob)
        if (edge.ndim != 2 or not edge.size or not np.isfinite(edge).all()
                or edge.min() < 0 or edge.max() > 1):
            raise ValueError('edge_prob must be a finite nonempty [h,w] probability grid in [0,1]')
        scores = self.reporter.add(frame, predictions, plan)
        if save:
            out = self.reporter.folder/'frames'/frame['name']
            out.mkdir(parents=True, exist_ok=True)
            _panels(out, frame, predictions, plan, edge, scores, self.c, self.reporter.sim)
            if self.c['save_depth_tiff']:
                tags = dict(units='m', sensor_hw=list(map(int, frame['sensor_hw'])),
                            origin_xy=[int(a)+1 for a in reversed(frame['origin_yx'])])
                tifffile.imwrite(out/'E_depth_m.tiff', np.asarray(predictions['E'], dtype='f'),
                                 metadata=tags)
            self.saved = True
        return scores

    def finish(self):
        if not self.saved:
            self.reporter.plots = False
        return self.reporter.finish()
