"""Reversible regular block interleaving for a DA encoder with 14 x 14 tokens."""
from numbers import Integral

import torch


def _pair(name, values, minimum=1):
    if (not isinstance(values, (tuple, list)) or len(values) != 2
            or any(not isinstance(n, Integral) or isinstance(n, bool) or n < minimum for n in values)):
        raise ValueError(f'{name} must be two integers >= {minimum}, got {values!r}')
    return tuple(map(int, values))


def _ceil(n, d):
    return (n + d - 1) // d


class BlockPhase:
    """Phase py*gx + px collects intact blocks (i*gy + py, j*gx + px).

    The crop's top left pixel defines the block and token origins. The full
    sensor origin is only added when returning absolute pixel coordinates.
    """
    token = 14

    def __init__(self, hw, block_hw, grid_xy):
        h, w = self.hw = _pair('hw', hw)
        bh, bw = self.block_hw = _pair('block_hw', block_hw)
        gx, gy = self.grid_xy = _pair('grid_xy', grid_xy)
        if bh % self.token or bw % self.token:
            raise ValueError(f'block_hw must be multiples of {self.token}, got {self.block_hw}')
        self.count = gx * gy
        ph, pw = self.part_hw = (_ceil(h, gy * bh) * bh, _ceil(w, gx * bw) * bw)
        self.padded_hw = (ph * gy, pw * gx)
        self.token_hw = (_ceil(h, self.token), _ceil(w, self.token))
        self.active = [py * gx + px for py in range(min(gy, _ceil(h, bh)))
                       for px in range(min(gx, _ceil(w, bw)))]

    def summary(self):
        return dict(hw=list(self.hw), block_hw=list(self.block_hw), grid_xy=list(self.grid_xy),
                    part_hw=list(self.part_hw), padded_hw=list(self.padded_hw),
                    pad_bottom_right=[a - b for a, b in zip(self.padded_hw, self.hw)],
                    token_hw=list(self.token_hw), count=self.count, active=self.active.copy())

    def _axes(self, ids, device, unit=1):
        """Broadcastable source indices. Storage scales with B*(part_h+part_w)."""
        if torch.is_tensor(ids):
            if ids.ndim != 1 or ids.dtype not in (torch.int8, torch.uint8, torch.int16,
                                                  torch.int32, torch.int64):
                raise ValueError('phase ids must be a 1D integer tensor')
            ids = ids.long()
            if ((ids < 0) | (ids >= self.count)).any():
                raise ValueError(f'phase ids must lie in [0, {self.count})')
            ids = ids.to(device=device, dtype=torch.long)
        else:
            ids = list(ids)
            if any(not isinstance(i, Integral) or isinstance(i, bool)
                   or not 0 <= i < self.count for i in ids):
                raise ValueError(f'phase ids must be integers in [0, {self.count}), got {ids!r}')
            ids = torch.tensor(ids, device=device, dtype=torch.long)
        gx, gy = self.grid_xy
        bh, bw = (n // unit for n in self.block_hw)
        ph, pw = (n // unit for n in self.part_hw)
        y = torch.arange(ph, device=device)
        x = torch.arange(pw, device=device)
        y = (y // bh * gy + ids[:, None] // gx) * bh + y % bh
        x = (x // bw * gx + ids[:, None] % gx) * bw + x % bw
        return y[:, :, None], x[:, None, :]

    def gather(self, plane, ids):
        """Gather a 2D measurement, target or mask. Zero-fill virtual pixels."""
        if tuple(plane.shape) != self.hw:
            raise ValueError(f'plane shape must be {self.hw}, got {tuple(plane.shape)}')
        h, w = self.hw
        y, x = self._axes(ids, plane.device)
        result = plane[y.clamp_max(h - 1), x.clamp_max(w - 1)]
        return result.masked_fill_((y >= h) | (x >= w), 0)

    def coords(self, ids, origin_yx, device):
        """[B,part_h,part_w,2] absolute zero-based (y,x). Padding is (-1,-1)."""
        oy, ox = _pair('origin_yx', origin_yx, minimum=0)
        h, w = self.hw
        y, x = self._axes(ids, device)
        coords = torch.stack(torch.broadcast_tensors(y + oy, x + ox), dim=-1)
        return coords.masked_fill_(((y >= h) | (x >= w))[..., None], -1)

    def restore(self, parts):
        """Undo all phases in ascending order, cropping away the right/bottom pad."""
        expected = (self.count, *self.part_hw)
        if tuple(parts.shape) != expected:
            raise ValueError(f'parts shape must be {expected}, got {tuple(parts.shape)}')
        h, w = self.hw
        gx, gy = self.grid_xy
        bh, bw = self.block_hw
        ph, pw = self.part_hw
        blocks = parts.reshape(gy, gx, ph // bh, bh, pw // bw, bw)
        return blocks.permute(2, 0, 3, 4, 1, 5).reshape(self.padded_hw)[:h, :w]

    def token_indices(self, ids, device):
        """Index flattened full-crop DA tokens. Retain partially observed edge tokens."""
        th, tw = self.token_hw
        y, x = self._axes(ids, device, unit=self.token)
        return (y * tw + x).masked_fill_((y >= th) | (x >= tw), -1).flatten(1)
