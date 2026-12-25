"""Native-pixel tests for constant metric planes and shifted tile layouts.

An edge near a tile seam is not necessarily a tiling artifact. At each layout's
exclusive seams compare the two reconstructions at *the same* sensor locations.
Positive excess in both directions supports grid dependence. It does not certify
metric accuracy or identify whether the cause is padding, context or sampling.
"""
from math import ceil, floor, isfinite, sqrt
from numbers import Integral, Real

import numpy as np


_CHUNK = 256 * 1024


def _mask(valid, *depths):
    mask = np.asarray(valid)
    if mask.ndim != 2 or not mask.size or mask.dtype.kind not in "biu":
        raise ValueError("valid must be a nonempty 2D boolean or integer mask")
    ok = mask != 0
    requested = int(ok.sum())
    for z in depths:
        if z.shape != mask.shape or z.dtype.kind not in "iuf":
            raise ValueError(f"depth must be a real array of shape {mask.shape}, got {z.shape} {z.dtype}")
        if z.dtype.kind == "f":
            for s in _strips(ok):
                ok[s] &= np.isfinite(z[s])
    count = int(ok.sum())
    return ok, dict(valid_pixels=count, nonfinite_pixels=requested-count)


def _strips(mask):
    rows = max(1, _CHUNK // mask.shape[1])
    for start in range(0, mask.shape[0], rows):
        yield slice(start, start + rows)


def plane_stats(pred, valid, depth_m=None):
    """Report population scatter in metres. Truth metrics require a known plane.

    The center covers the middle half of each input dimension (pixel centers
    strictly inside the rectangle). The outer region is its valid complement.
    """
    if depth_m is not None:
        if (isinstance(depth_m, bool) or not isinstance(depth_m, Real)
                or not isfinite(depth_m) or depth_m <= 0):
            raise ValueError("depth_m must be None or a positive finite plane distance in metres")
        depth_m = float(depth_m)
    pred = np.asarray(pred)
    ok, stats = _mask(valid, pred)
    n = stats["valid_pixels"]
    stats.update(mean_m=None, std_m=None, bias_m=None, mae_m=None, rmse_m=None,
                 center_mean_m=None, outer_mean_m=None, outer_minus_center_m=None)
    if not n:
        return stats
    total = float(np.sum(pred, where=ok, dtype=np.float64))
    mu = total / n
    sse = sae = 0.
    for s in _strips(ok):
        z = pred[s][ok[s]].astype(np.float64, copy=False)
        sse += float(np.square(z - mu).sum())
        if depth_m is not None:
            sae += float(np.abs(z - depth_m).sum())
    stats.update(mean_m=mu, std_m=sqrt(sse/n))
    if depth_m is not None:
        bias = mu-depth_m
        stats.update(bias_m=bias, mae_m=sae/n, rmse_m=sqrt(sse/n + bias*bias))
    region = tuple(slice((d+2)//4, d-(d+2)//4) for d in pred.shape)
    count = int(ok[region].sum())
    subtotal = float(np.sum(pred[region], where=ok[region], dtype=np.float64))
    if count:
        stats["center_mean_m"] = subtotal/count
    if count < n:
        stats["outer_mean_m"] = (total-subtotal)/(n-count)
    if 0 < count < n:
        stats["outer_minus_center_m"] = stats["outer_mean_m"]-stats["center_mean_m"]
    return stats


def seam_lines(plan):
    """Return (horizontal y, vertical x) midlines on zero-based pixel centers."""
    lines = []
    for key, width in zip(("starts_y", "starts_x"), plan["tile_hw"]):
        starts = plan[key]
        if (not isinstance(width, Integral) or width < 1 or not len(starts)
                or any(not isinstance(v, Integral) for v in starts) or starts[0] != 0
                or any(not 0 < b-a <= width for a, b in zip(starts, starts[1:]))):
            raise ValueError(f"{key} must start at zero and increase without gaps")
        lines.append([float(a+width-1+b)/2 for a,b in zip(starts, starts[1:])])
    if len(lines) != 2:
        raise ValueError("tile_hw requires height and width")
    return tuple(lines)


def _seam_scores(base, moved, ok, plans, band):
    # Integrate gradients and endpoint jumps on complete, valid 1D profiles.
    # Each row below is [profile count, adjacent pair count, sum |grad|, sum |jump|]
    # with signed excesses (owner grid minus other grid) in the last two columns.
    sums = [[0, 0, 0., 0.] for _ in plans]
    lines = [seam_lines(p) for p in plans]
    for p in plans:
        extent = tuple(p[key][-1]+w for key, w in zip(("starts_y", "starts_x"), p["tile_hw"]))
        if extent != ok.shape:
            raise ValueError(f"tile plan covers {extent}, expected {ok.shape}")
    for axis in (0, 1):
        masks = ok if axis == 0 else ok.T
        maps = (base, moved) if axis == 0 else (base.T, moved.T)
        # No crossings with either layout, even if the perpendicular grid didn't move.
        keep = np.ones(masks.shape[1], dtype=bool)
        for grid in lines:
            for c in grid[1-axis]:
                keep[max(0, ceil(c-band)):floor(c+band)+1] = False
        centers = sorted((c,i) for i, grid in enumerate(lines) for c in grid[axis])
        for j, (c, owner) in enumerate(centers):
            if ((j and c-centers[j-1][0] <= 2*band)
                    or (j+1 < len(centers) and centers[j+1][0]-c <= 2*band)):
                continue
            l, r = ceil(c-band), floor(c+band)
            if l < 0 or r >= len(masks):
                continue
            good = keep & masks[l:r+1].all(axis=0)
            n = int(good.sum())
            if not n:
                continue
            acc = sums[owner]
            acc[0] += n
            acc[1] += n*(r-l)
            for index, z in enumerate(maps):
                sign = 1 if index == owner else -1
                strip = np.asarray(z[l:r+1, good], dtype=np.float64)
                acc[2] += sign * float(np.abs(np.diff(strip, axis=0)).sum())
                acc[3] += sign * float(np.abs(strip[-1]-strip[0]).sum())
    report = {}
    for name, (n, k, g, s) in zip(("base", "moved"), sums):
        report[name+"_seam_profiles"] = n
        report[name+"_seam_grad_excess_m"] = g/k if k else None
        report[name+"_seam_step_excess_m"] = s/n if n else None
    for field in ("seam_grad_excess_m", "seam_step_excess_m"):
        a, b = report["base_"+field], report["moved_"+field]
        report[field] = (a+b)/2 if a is not None and b is not None else None
    return report


def shift_stats(base, moved, valid, base_plan, moved_plan, band_px=12):
    """Compare registered predictions. Only the internal window layout may change.

    shift_bias_m = mean(moved-base). The centered MAE removes this scalar
    before taking absolute differences. Seam bands are +/- band_px around
    overlap midlines. A gradient is a one-pixel absolute difference normal
    to a seam. A step is the absolute difference across the full band.
    The combined seam excess is the mean of the two layout-specific excesses.
    Missing support for either direction makes the combined score undefined.
    """
    if isinstance(band_px, bool) or not isinstance(band_px, Integral) or band_px < 1:
        raise ValueError("band_px must be a positive integer half-width in pixels")
    base, moved = np.asarray(base), np.asarray(moved)
    ok, stats = _mask(valid, base, moved)
    n = stats["valid_pixels"]
    stats.update(shift_mae_m=None, shift_p95_m=None, shift_bias_m=None, shift_centered_mae_m=None)
    if n:
        # One packed signed difference buffer. Reuse it for the exact percentile.
        d = np.empty(n, dtype=np.result_type(base.dtype, moved.dtype, np.float32))
        pos = 0
        for s in _strips(ok):
            v = ok[s]
            stop = pos + int(v.sum())
            np.subtract(moved[s][v], base[s][v], out=d[pos:stop], dtype=d.dtype)
            pos = stop
        bias = float(d.mean(dtype=np.float64))
        centered = 0.
        for i in range(0, n, _CHUNK):
            centered += float(np.abs(d[i:i+_CHUNK].astype(np.float64) - bias).sum())
        np.abs(d, out=d)
        stats.update(shift_bias_m=bias, shift_centered_mae_m=centered/n,
                     shift_mae_m=float(d.mean(dtype=np.float64)),
                     shift_p95_m=float(np.percentile(d, 95, overwrite_input=True)))
        del d
    stats.update(_seam_scores(base, moved, ok, (base_plan, moved_plan), int(band_px)))
    return stats
