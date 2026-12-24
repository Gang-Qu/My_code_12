"""Relative depth offsets estimated once per frame from adjacent native tiles."""
import math
from numbers import Real

import numpy as np
import torch


def validate_tile_bias(c):
    for key, default in (('tile_bias_strength', 0.), ('tile_bias_limit_m', .5)):
        v = c.get(key, default)
        strength = key == 'tile_bias_strength'
        if (isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                or (not 0 <= v <= 1 if strength else v <= 0)):
            raise ValueError(f'{key}={v!r}: require 0 <= tile_bias_strength <= 1 and tile_bias_limit_m > 0')


def _fit(n, i, j, area, delta):
    """Solve min sum(area * (b[i]-b[j]-delta)^2) with a matrix-free Laplacian.

    An edge (i,j) points from the earlier tile to the later tile. Its target
    is median(depth[j]-depth[i]). Normal equations preserve each component's
    zero mean, since the initial guess is zero and every edge sums to zero.
    """
    def divergence(v):
        return np.bincount(i, v, minlength=n) - np.bincount(j, v, minlength=n)

    offsets = np.zeros(n)
    r = divergence(area * delta)
    p = r.copy()
    rr = np.sum(r*r)
    tol = rr * 1e-20
    for _ in range(2*n):
        if rr <= tol:
            break
        ap = divergence(area * (p[i] - p[j]))
        denom = np.sum(p * ap)
        if denom <= 0:
            break
        step = rr / denom
        offsets += step * p
        r -= step * ap
        prev, rr = rr, np.sum(r*r)
        p = r + (rr / prev) * p
    if not np.isfinite(offsets).all() or rr > tol:
        raise FloatingPointError('Tile bias fit did not converge. Check depth predictions and window geometry.')
    return offsets


def _bound(offsets, component, minima, limit):
    """Keep the tile mean fixed in each component, even when near points limit shifts."""
    counts = np.bincount(component)
    offsets -= (np.bincount(component, offsets) / counts)[component]
    peak = np.zeros(len(counts))
    np.maximum.at(peak, component, np.abs(offsets))
    offsets *= (limit / np.maximum(limit, peak))[component]
    # Do not let a negative shift turn a valid depth negative. Project back
    # onto zero sum by finding a common shift, with each tile's lower bound.
    low = -np.maximum(0., minima)
    limited = peak > limit
    if (offsets < low).any():
        limited[component[offsets < low]] = True
        lo, hi = np.zeros_like(peak), peak.clip(max=limit)
        for _ in range(50):
            mid = (lo + hi) / 2
            positive = np.bincount(component, np.maximum(offsets - mid[component], low)) > 0
            lo, hi = np.where(positive, mid, lo), np.where(positive, hi, mid)
        offsets = np.maximum(offsets - hi[component], low)
    return offsets, int(limited.sum())


class TileBias:
    """Keep only one row of bottom strips, one right strip and scalar statistics."""
    def __init__(self, plan, c):
        self.strength = float(c['tile_bias_strength'])
        self.limit = float(c.get('tile_bias_limit_m', .5))
        self.hw = plan['tile_hw']
        self.starts = plan['starts_y'], plan['starts_x']
        self.rows, self.cols = plan['grid_hw']
        self.above, self.left = [None] * self.cols, None
        self.edges, self.deltas, self.minima = [], [], []

    @torch.no_grad()
    def update(self, i, j, depth):
        k = len(self.minima)
        if k >= self.rows*self.cols or (i, j) != divmod(k, self.cols):
            raise ValueError('Tile bias fitting requires row-major order')
        self.minima.append(depth.amin())
        for axis, pos, stride, prev in ((0, i, self.cols, self.above[j]), (1, j, 1, self.left)):
            if prev is not None:
                diff = depth.narrow(axis, 0, prev.shape[axis]).float() - prev.float()
                # Average both central values for even overlap sizes.
                d = diff.median()
                if diff.numel() % 2 == 0:
                    d = .5*d - .5*(-diff).median()
                self.deltas.append(d)
                self.edges.append((k - stride, k, diff.numel()))
            starts, width = self.starts[axis], self.hw[axis]
            step = starts[pos+1] - starts[pos] if pos+1 < len(starts) else width
            # Clone because even a contiguous slice can retain a whole batch.
            tail = depth.narrow(axis, step, width-step).clone() if step < width else None
            if axis == 0:
                self.above[j] = tail
            else:
                self.left = tail

    @torch.no_grad()
    def apply(self, output, wy, wx):
        n = self.rows * self.cols
        if len(self.minima) != n:
            raise ValueError('Incomplete tile bias graph')
        report = dict(strength=self.strength, limit_m=self.limit, components=n, pairs=len(self.edges),
                      mean_abs_median_before_m=None, mean_abs_median_after_m=None,
                      max_abs_offset_m=0., limited_components=0)
        if not self.edges:
            return report
        # Transfer only scalar statistics once per frame. Connected components
        # are Cartesian products of runs separated by non-overlapping steps.
        values = torch.stack(self.deltas + self.minima).float().cpu().numpy().astype(float)
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite depth in tile bias data')
        delta, minima = values[:-n], values[-n:]
        i, j, area = np.asarray(self.edges).T
        ry, rx = [np.r_[0, np.cumsum(np.diff(s) >= w)] for s, w in zip(self.starts, self.hw)]
        component = (ry[:, None] * (rx[-1]+1) + rx[None, :]).ravel()
        offsets = _fit(n, i, j, area, delta)
        offsets, limited = _bound(offsets, component, minima, self.limit)
        offsets *= self.strength
        report.update(components=int(component.max()+1), limited_components=limited,
                      max_abs_offset_m=float(np.abs(offsets).max()),
                      mean_abs_median_before_m=float(np.abs(delta).mean()),
                      mean_abs_median_after_m=float(np.abs(delta + offsets[j] - offsets[i]).mean()))
        # Cosine blending is linear. Add only the scalar offsets in a second
        # pass with the exact same normalized weights, without rerunning the net.
        h, w = self.hw
        for k, shift in enumerate(offsets):
            if shift:
                r, s = divmod(k, self.cols)
                y, x = self.starts[0][r], self.starts[1][s]
                output[y:y+h, x:x+w].addcmul_(wy[r][:, None], wx[s][None, :], value=float(shift))
        return report
