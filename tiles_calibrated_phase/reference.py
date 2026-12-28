"""Unmodified local Tiles output and sampled cross-window agreement for calibration."""
from pathlib import Path
import sys

import numpy as np
import torch

_PARENT = str(Path(__file__).resolve().parents[1])
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
from tile_inference import tile_plan, tiled_predict


class _ObserveTiles:
    """Collect Welford moments before cosine blending, retaining no full-size tiles."""
    def __init__(self, net, image, origin, step, total, verbose):
        self.net, self.origin, self.step = net, origin, step
        self.done, self.total, self.verbose = 0, total, verbose
        self.count = torch.zeros_like(image[::step, ::step], dtype=torch.float32)
        self.mean = torch.zeros_like(self.count)
        self.m2 = torch.zeros_like(self.count)

    def forward_tiles(self, parts, starts, sensor):
        values = self.net.forward_tiles(parts, starts, sensor)
        if values.shape != parts.shape:
            raise ValueError(f'forward_tiles returned {values.shape}, expected {parts.shape}')
        s = self.step
        for z, (sy, sx) in zip(values, starts):
            # Starts are absolute detector coordinates. The sampling grid begins
            # at (0,0) of the common ROI, even for an off-grid last window.
            y, x = sy - self.origin[0], sx - self.origin[1]
            sub = z[(-y) % s::s, (-x) % s::s].float()
            if not sub.numel():
                continue
            i, j = (y+s-1)//s, (x+s-1)//s
            roi = np.s_[i:i+sub.shape[0], j:j+sub.shape[1]]
            n, mean = self.count[roi], self.mean[roi]
            n.add_(1.)
            delta = sub - mean
            mean.addcdiv_(delta, n)
            self.m2[roi].addcmul_(delta, sub-mean)
        self.done += len(starts)
        if self.verbose:
            print(f'\r[tiles] {self.done}/{self.total}', end='\n' if self.done == self.total else '', flush=True)
        return values

    def confidence(self, sigma):
        count = self.count.cpu().numpy()
        if not count.all():
            raise RuntimeError('Uncovered samples on Tiles confidence lattice')
        # Equal weights here: disagreement on either side of a seam matters
        # even if cosine blending makes one window almost invisible.
        var = (self.m2 / self.count).clamp_min_(0.)
        conf = (1. / (1. + var / sigma**2)).cpu().numpy()
        overlap = count > 1
        spread = var.sqrt().cpu().numpy()[overlap]
        diagnostics = dict(
            fit_step_px=self.step, sample_hw=list(count.shape), sampled_pixels=int(count.size),
            max_windows=int(count.max()), overlap_pixels=int(spread.size),
            overlap_fraction=float(overlap.mean()), overlap_sigma_m=sigma,
            overlap_std_mean_m=float(spread.mean()) if spread.size else None,
            overlap_std_max_m=float(spread.max()) if spread.size else None,
            mean_confidence=float(conf.mean()),
        )
        return conf, diagnostics


@torch.no_grad()
def raw_tiles(net, cfg, frame, device, c, verbose=True):
    """Return original Tiles, sampled confidence, plan and overlap diagnostics.

    Confidence measures disagreement only. A single prediction receives 1 as
    a neutral weight. The caller must still mask invalid measurement pixels.
    """
    step = c['fit_step_px']
    sigma = float(c['overlap_sigma_m'])
    if type(step) is not int or step < 1:
        raise ValueError('fit_step_px must be a positive integer')
    if not 0 < sigma < np.inf:
        raise ValueError('overlap_sigma_m must be positive and finite')
    y = torch.as_tensor(frame['y'], dtype=torch.float32, device=device)
    origin, sensor = frame['origin_yx'], frame['sensor_hw']
    local = dict(cfg, use_global_depth=False, tile_bias_strength=0.)
    plan = tile_plan(y.shape, local)
    rows, cols = plan['grid_hw']
    observer = _ObserveTiles(net, y, origin, step, rows*cols, verbose)
    precision = local.get('inference_precision', 'float32')
    with torch.autocast(y.device.type, dtype=getattr(torch, precision), enabled=precision != 'float32'):
        depth = tiled_predict(observer, y, local, origin, sensor)
    conf, diagnostics = observer.confidence(sigma)
    return depth.cpu().numpy(), conf, plan, diagnostics
