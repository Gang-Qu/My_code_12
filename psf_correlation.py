"""Fixed doublet cues from measurements at native sensor pitch."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _box15(x):
    # Uniform local mean. Truncated windows at an image boundary still preserve DC.
    x = F.avg_pool2d(x, (1, 15), 1, (0, 7), count_include_pad=False)
    return F.avg_pool2d(x, (15, 1), 1, (7, 0), count_include_pad=False)


def _moments(x, scale):
    # A fixed divisor lets incomplete windows contribute less evidence against
    # the noise floor. Both grids have the same 4x4 output cell centres.
    if scale == 2:
        x = F.avg_pool2d(x, 2, 2, ceil_mode=True, divisor_override=4)
    k = 5 if scale == 2 else 7
    return F.avg_pool2d(x, k, 1, k // 2)


class SparseCorrelation(nn.Module):
    """Return a normalized high-pass plane and quarter-resolution optical cues.

    Channel 0 is local high-pass energy / (energy + noise_floor**2).
    The rest are grouped by scale (2 then 4), lag, and direction (horizontal,
    vertical, down-right, down-left). Lag 5 at scale 2 tests a 10-pixel
    horizontal or vertical separation. A diagonal lag applies to *each* axis.

    For each offset, a and b are box samples of the locally demeaned image
    taken symmetrically about the same location. An incomplete pair contributes
    zero to all three moments. The cue is E[ab]/sqrt((E[aa]+v)(E[bb]+v)),
    with v=(noise_floor/scale)**2, the nominal variance of averaged independent
    noise. These are regularized local correlations, not depth probabilities.
    """
    def __init__(self, lags=(2, 3, 5, 7), noise_floor=0.01):
        super().__init__()
        if (not isinstance(lags, (list, tuple)) or not lags or
                any(type(n) is not int or n <= 0 for n in lags) or len(set(lags)) != len(lags)):
            raise ValueError('lags must be a nonempty sequence of distinct positive integer grid offsets')
        if type(noise_floor) not in (int, float) or not math.isfinite(noise_floor) or noise_floor <= 0:
            raise ValueError('noise_floor must be positive and finite, in linear measurement units')
        self.lags = tuple(lags)
        self.noise_floor = float(noise_floor)
        self.channels = 1 + 8 * len(lags)
        self.offsets = tuple(d for n in lags for d in ((0, n), (n, 0), (n, n), (n, -n)))
        radius = torch.tensor(self.offsets, dtype=torch.long).abs().T[:, :, None, None]
        self.register_buffer('_radius', radius, persistent=False)

    def _scale(self, residual, scale):
        b, _, h, w = residual.shape
        if min(h, w) < scale:
            return residual.new_zeros(b, len(self.offsets), (h+3)//4, (w+3)//4)
        rows, cols = (h+scale-1)//scale, (w+scale-1)//scale
        # Half-step samples allow odd lags to share the exact same midpoint
        # as even lags. They are produced once, with no dense displacement volume.
        grid = F.avg_pool2d(residual, scale, scale//2)
        gh, gw = grid.shape[-2:]
        ry = 2 * torch.arange(rows, device=grid.device)
        rx = 2 * torch.arange(cols, device=grid.device)
        valid_y = torch.minimum(ry, gh-1-ry)[:, None] >= self._radius[0]
        valid_x = torch.minimum(rx, gw-1-rx) >= self._radius[1]
        valid = valid_y & valid_x
        my, mx = min(max(self.lags), gh), min(max(self.lags), gw)
        src = F.pad(grid, (mx, mx+2, my, my+2))

        def endpoint(dy, dx):
            # Infeasible offsets on tiny images are masked out above.
            y = my + (dy if abs(dy) <= my else 0)
            x = mx + (dx if abs(dx) <= mx else 0)
            return src[:, :, y:y+rows*2:2, x:x+cols*2:2]

        left = torch.cat([endpoint(-dy, -dx) for dy, dx in self.offsets], 1) * valid
        right = torch.cat([endpoint(dy, dx) for dy, dx in self.offsets], 1) * valid
        dot = _moments(left * right, scale)
        variance = max((self.noise_floor / scale)**2, torch.finfo(torch.float32).tiny)
        a = _moments(left.square(), scale) + variance
        b = _moments(right.square(), scale) + variance
        return dot * a.rsqrt() * b.rsqrt()

    def forward(self, y):
        if y.ndim != 4 or y.shape[1] != 1 or min(y.shape[-2:]) < 1 or not y.is_floating_point():
            raise ValueError('SparseCorrelation expects a floating measurement [B,1,H,W]')
        with torch.autocast(device_type=y.device.type, enabled=False):
            y = y.float()
            residual = y - _box15(y)
            energy = _box15(residual.square())
            power = energy + max(self.noise_floor**2, torch.finfo(torch.float32).tiny)
            high = residual * power.rsqrt()
            confidence = F.avg_pool2d(energy / power, 4, 4, ceil_mode=True)
            features = torch.cat((confidence, self._scale(residual, 2), self._scale(residual, 4)), 1)
            return high, features
