"""Compare consecutive windows on the same sensor pixels before cosine fusion."""
import math

import torch


class TileConsistency:
    """Stream one row of bottom strips and one right strip, in row-major order.

    Each overlapping horizontal or vertical neighbor pair contributes once.
    MAE is weighted by overlapping pixel counts. Absolute mean signed bias is
    averaged per pair, so opposite offsets on different seams cannot cancel.
    These are agreement scores without any reference to ground truth.
    """

    def __init__(self, plan):
        self.size = tuple(plan['tile_hw'])
        self.starts = plan['starts_y'], plan['starts_x']
        self.rows, self.cols = plan['grid_hw']
        self.above = [None] * self.cols
        self.left = None
        self.index = 0
        self.pairs = [0, 0]
        self.pixels = [0, 0]
        self.sums = None

    @torch.no_grad()
    def update(self, i, j, local, corrected):
        """Compare original and globally corrected metric depths, both [H,W]."""
        if (i, j) != divmod(self.index, self.cols) or i >= self.rows:
            raise ValueError(f'Expected tile {divmod(self.index, self.cols)} in row-major order, got {(i,j)}')
        if tuple(local.shape) != self.size or tuple(corrected.shape) != self.size:
            raise ValueError(f'Expected two depth maps of tile_hw={self.size}')
        if self.sums is None:
            # [vertical/horizontal, local/corrected, absolute error sum/absolute pair bias sum]
            self.sums = local.new_zeros((2, 2, 2), dtype=torch.float32)

        for axis, k, cached in ((0, i, self.above[j]), (1, j, self.left)):
            if cached is not None:
                n = cached.shape[axis+1]
                strip = torch.stack([a.narrow(axis, 0, n) for a in (local, corrected)])
                diff = (strip.float() - cached.float()).flatten(1)
                self.sums[axis, :, 0].add_(diff.abs().sum(1))
                self.sums[axis, :, 1].add_(diff.mean(1).abs())
                self.pairs[axis] += 1
                self.pixels[axis] += diff.shape[1]

            # Copy only the next overlap. Keeping slices would retain the full batch.
            starts, width = self.starts[axis], self.size[axis]
            shift = starts[k+1] - starts[k] if k+1 < len(starts) else width
            edge = None
            if shift < width:
                edge = torch.stack([a.narrow(axis, shift, width-shift) for a in (local, corrected)])
            if axis == 0:
                self.above[j] = edge
            else:
                self.left = edge
        self.index += 1

    def result(self):
        """Synchronize once per frame. Missing overlaps have no defined score."""
        if self.index != self.rows * self.cols:
            raise ValueError(f'Incomplete tiles: {self.index}/{self.rows * self.cols}')
        sums = self.sums.tolist()
        if not all(math.isfinite(x) for axis in sums for view in axis for x in view):
            raise FloatingPointError('Nonfinite depth difference in an overlapping tile pair')

        def report(axes):
            pairs = sum(self.pairs[a] for a in axes)
            pixels = sum(self.pixels[a] for a in axes)
            row = dict(pairs=pairs, pair_pixels=pixels)
            for v, name in enumerate(('local', 'corrected')):
                total = sum(sums[a][v][0] for a in axes)
                bias = sum(sums[a][v][1] for a in axes)
                row[name] = dict(overlap_mae_m=total/pixels if pixels else None,
                                 mean_abs_pair_bias_m=bias/pairs if pairs else None)
            return row

        return dict(units='m', all=report((0, 1)), vertical=report((0,)), horizontal=report((1,)))
