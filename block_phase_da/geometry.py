"""Reversible regular or grouped block interleaving for DA's 14 x 14 tokens."""
from numbers import Integral

import torch


def _pair(name, values, minimum=1):
    if (not isinstance(values, (tuple, list)) or len(values) != 2
            or any(not isinstance(n, Integral) or isinstance(n, bool) or n < minimum for n in values)):
        raise ValueError(f'{name} must be two integers >= {minimum}, got {values!r}')
    return tuple(map(int, values))


def _ceil(n, d):
    return (n + d - 1) // d


def _layout(blocks, phases, grouped):
    """Partition the padded block axis, with the same real-block counts as regular phases."""
    width = _ceil(blocks, phases)
    if not grouped or width == 1:
        return [1] * width, [list(range(p, phases * width, phases)) for p in range(phases)]
    sizes = [2] * (width // 2)
    sizes[len(sizes) // 2] += width % 2
    rows = [[] for _ in range(phases)]
    start, pad = 0, blocks
    for size in sizes:
        # The final group may be incomplete. Spread padding over the last phases,
        # so a short crop never wastes a whole phase when each could see real data.
        base, extra = divmod(min(blocks - start, size * phases), phases)
        for p, row in enumerate(rows):
            n = base + (p < extra)
            row.extend(range(start, start + n))
            start += n
            if n < size:  # at most phases-1 pad blocks in the entire axis
                row.append(pad)
                pad += 1
    return sizes, rows


def _adjacency(rows, blocks):
    """Fraction of within-phase block transitions that preserve physical adjacency."""
    valid = adjacent = 0
    for row in rows:
        for a, b in zip(row, row[1:]):
            if b < blocks:
                valid += 1
                adjacent += b == a + 1
    return adjacent / valid if valid else None


class BlockPhase:
    """Phase py*gx + px selects the Cartesian product of two ordered block lists.

    The crop's top left pixel defines the block and token origins. The full
    sensor origin is only added when returning absolute pixel coordinates.
    """
    token = 14

    def __init__(self, hw, block_hw, grid_xy, grouped=False):
        h, w = self.hw = _pair('hw', hw)
        bh, bw = self.block_hw = _pair('block_hw', block_hw)
        gx, gy = self.grid_xy = _pair('grid_xy', grid_xy)
        if type(grouped) is not bool:
            raise ValueError(f'grouped_sampling must be True or False, got {grouped!r}')
        self.grouped = grouped
        if bh % self.token or bw % self.token:
            raise ValueError(f'block_hw must be multiples of {self.token}, got {self.block_hw}')
        self.count = gx * gy
        ph, pw = self.part_hw = (_ceil(h, gy * bh) * bh, _ceil(w, gx * bw) * bw)
        self.padded_hw = (ph * gy, pw * gx)
        self.token_hw = (_ceil(h, self.token), _ceil(w, self.token))
        ny, nx = self.real_blocks_hw = (_ceil(h, bh), _ceil(w, bw))
        self.y_groups, self.y_blocks = _layout(ny, gy, grouped)
        self.x_groups, self.x_blocks = _layout(nx, gx, grouped)
        self.active = [py * gx + px for py in range(min(gy, ny)) for px in range(min(gx, nx))]
        self._axis_cache = {}

    def summary(self):
        ny, nx = self.real_blocks_hw
        return dict(hw=list(self.hw), block_hw=list(self.block_hw), grid_xy=list(self.grid_xy),
                    part_hw=list(self.part_hw), padded_hw=list(self.padded_hw),
                    pad_bottom_right=[a - b for a, b in zip(self.padded_hw, self.hw)],
                    grouped_sampling=self.grouped, group_sizes_yx=[self.y_groups, self.x_groups],
                    phase0_block_indices_yx=[self.y_blocks[0], self.x_blocks[0]],
                    adjacent_block_fraction_yx=[_adjacency(self.y_blocks, ny), _adjacency(self.x_blocks, nx)],
                    token_hw=list(self.token_hw), count=self.count, active=self.active.copy())

    def _group_axes(self, device, unit):
        # Reuse small 1D tables across all phase micro-batches. A table is shared
        # by gather and coords, while token_indices uses the exact same block order.
        key = (device, unit)
        if key not in self._axis_cache:
            def index(rows, side):
                ids = torch.tensor(rows, device=device, dtype=torch.long)
                stride = side // unit
                offsets = torch.arange(stride, device=device)
                return (ids[:, :, None] * stride + offsets).flatten(1)
            self._axis_cache[key] = (index(self.y_blocks, self.block_hw[0]),
                                     index(self.x_blocks, self.block_hw[1]))
        return self._axis_cache[key]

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
        if self.grouped:
            y, x = self._group_axes(ids.device, unit)
            return y.index_select(0, ids // gx)[:, :, None], x.index_select(0, ids % gx)[:, None, :]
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
        if self.grouped:
            # Invert at block resolution, avoiding an H x W tensor of 64-bit indices.
            iy = torch.tensor(self.y_blocks, device=parts.device).flatten().argsort()[:, None]
            ix = torch.tensor(self.x_blocks, device=parts.device).flatten().argsort()[None, :]
            ny, nx = ph // bh, pw // bw
            ordered = blocks.transpose(3, 4)[iy // ny, ix // nx, iy % ny, ix % nx]
            return ordered.transpose(1, 2).reshape(self.padded_hw)[:h, :w]
        return blocks.permute(2, 0, 3, 4, 1, 5).reshape(self.padded_hw)[:h, :w]

    def token_indices(self, ids, device):
        """Index flattened full-crop DA tokens. Retain partially observed edge tokens."""
        th, tw = self.token_hw
        y, x = self._axes(ids, device, unit=self.token)
        return (y * tw + x).masked_fill_((y >= th) | (x >= tw), -1).flatten(1)
