"""Stratified native-resolution references sampled from one measurement ROI."""
import torch


def _starts(index, size, patch, count, generator):
    # Partition *legal starts*, so even a large crop never wraps or changes pitch.
    if patch > size:
        return torch.full_like(index, -((patch - size) // 2))
    positions = size - patch + 1
    lo = index * positions // count
    width = ((index + 1) * positions // count - lo).clamp_min(1)
    if generator is None:
        return lo + (width - 1) // 2
    u = torch.rand(index.shape, device=index.device, generator=generator, dtype=torch.float32)
    return lo + (u * width).long().minimum(width - 1)


def stratified_starts(hw, grid_hw, patch_hw, device, seed=None):
    """Return [M,2] top-left indices. A seed draws positions, None uses centres."""
    generator = None
    if seed is not None:
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be None or an unsigned 64-bit integer")
        generator = torch.Generator(device=device).manual_seed(seed)
    gh, gw = grid_hw
    idx = torch.arange(gh * gw, device=device)
    return torch.stack([_starts(cell,hw[a],patch_hw[a],grid_hw[a],generator)
                        for a,cell in enumerate((idx // gw,idx % gw))],1)


def sample_references(y, valid, origin_yx, sensor_hw, grid_hw, patch_hw, *, seed=None):
    """Return [M,2,ph,pw] (intensity, validity) and [M,2] sensor (y,x) in [-1,1].

    M = grid_h * grid_w, row-major. Each cell samples an independent start
    during training. None selects the central start for deterministic inference.
    Tiny ROIs repeat unavoidable starts and use masked zero padding. Coordinates
    refer to the centre of the native footprint, excluding any padding.
    """
    if y.ndim != 2 or not y.is_floating_point() or min(y.shape) < 1:
        raise ValueError("y must be a nonempty floating-point H x W image")
    if valid.shape != y.shape or valid.dtype != torch.bool or valid.device != y.device:
        raise ValueError("valid must be a boolean mask with the same shape and device as y")
    for name, pair in (("origin_yx", origin_yx), ("sensor_hw", sensor_hw),
                       ("grid_hw", grid_hw), ("patch_hw", patch_hw)):
        low = 0 if name == "origin_yx" else 1
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(type(n) is not int or n < low for n in pair)):
            raise ValueError(f"{name}={pair!r} must contain two integers >= {low}")
    if any(a+n > full for a, n, full in zip(origin_yx, y.shape, sensor_hw)):
        raise ValueError(f"origin_yx={origin_yx}, ROI={tuple(y.shape)} exceeds sensor_hw={sensor_hw}")
    starts = stratified_starts(y.shape,grid_hw,patch_hw,y.device,seed)
    indices, centres = [], []
    for axis in range(2):
        n, p = y.shape[axis], patch_hw[axis]
        start = starts[:,axis]
        indices.append(start[:, None] + torch.arange(p, device=y.device))
        centre = start.clamp_min(0).float() + origin_yx[axis] + (min(n, p) - 1) * .5
        centres.append(2 * centre / max(1, sensor_hw[axis] - 1) - 1)

    # Index just M patches. Do not expand all overlapping crops of the sensor.
    row, col = indices[0][:, :, None], indices[1][:, None, :]
    h, w = y.shape
    iy, ix = row.clamp(0, h-1), col.clamp(0, w-1)
    samples = y[iy, ix].float()
    ok = valid[iy, ix] & torch.isfinite(samples)
    if h < patch_hw[0] or w < patch_hw[1]:
        ok &= (row >= 0) & (row < h) & (col >= 0) & (col < w)
    return torch.stack((samples.masked_fill(~ok, 0.), ok.float()), 1), torch.stack(centres, 1)
