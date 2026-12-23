"""Single-channel metric depth from native-pitch coded measurements."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class LocalBlock(nn.Module):
    """Depthwise spatial filtering, per-pixel channel mixing and a residual gate."""
    def __init__(self, channels, dilation=1):
        super().__init__()
        # No statistics across different windows, scenes or positions.
        self.norm = nn.LayerNorm(channels)
        self.spatial = nn.Conv2d(channels, channels, 5, padding=2*dilation,
                                 dilation=dilation, groups=channels)
        self.expand = nn.Conv2d(channels, 2*channels, 1)
        self.project = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        y = self.norm(x.movedim(1, -1)).movedim(-1, 1)
        value, gate = self.expand(self.spatial(y)).chunk(2, dim=1)
        return x + self.project(value * gate)


def down(n, dilations):
    return nn.Sequential(nn.Conv2d(n, n*2, 3, stride=2, padding=1), nn.SiLU(),
                         *(LocalBlock(2*n, d) for d in dilations))


class Encoder(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.stem = nn.Conv2d(4, n, 3, padding=1)
        self.quarter = down(n, (1,))
        self.eighth = down(2*n, (1, 1))
        self.context = down(4*n, (1, 2, 1))

    def forward(self, y, position):
        h, w = y.shape[-2:]
        if h % 2 or w % 2:
            y = F.pad(y, (0, w % 2, 0, h % 2), mode='replicate')
        # Keep all four neighbouring samples. The first convolution mixes them.
        x = self.stem(F.pixel_unshuffle(y, 2))
        x = F.silu(x if position is None else x + position)
        x4 = self.quarter(x)
        x8 = self.eighth(x4)
        return x, x4, x8, self.context(x8)


class Up(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.reduce = nn.Conv2d(n*2, n, 1)
        self.mix = nn.Sequential(nn.Conv2d(n, n, 3, padding=1), nn.SiLU())

    def forward(self, x, skip):
        x = F.interpolate(self.reduce(x), size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.mix(x + skip)


class Decoder(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.up8, self.up4, self.up2 = Up(4*n), Up(2*n), Up(n)
        self.coarse = nn.Conv2d(n, 1, 3, padding=1)
        # Guide only the fine correction with the original measurement.
        self.detail = nn.Sequential(nn.Conv2d(2, 8, 3, padding=1), nn.SiLU(), nn.Conv2d(8, 1, 3, padding=1))
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)
        nn.init.constant_(self.coarse.bias, 3.)

    def forward(self, y, features):
        x2, x4, x8, x16 = features
        x = self.up2(self.up4(self.up8(x16, x8), x4), x2)
        h, w = y.shape[-2:]
        # A padded right/bottom sample must not rescale an odd-width sensor ROI.
        z = F.interpolate(self.coarse(x), scale_factor=2, mode='bilinear', align_corners=False)
        z = z[:, :, :h, :w].float()
        edge = self.detail(torch.cat((z, y), dim=1))
        return F.softplus(z + edge.float())[:, 0]


class PSFLite(nn.Module):
    """No DA or detector weights. Coordinates, if used, are supplied per 2×2 cell."""
    def __init__(self, width=16, contrast_gain=0.):
        super().__init__()
        if type(width) is not int or width < 4:
            raise ValueError('psf_lite_width must be an integer >= 4')
        if (type(contrast_gain) not in (int, float) or not math.isfinite(contrast_gain)
                or contrast_gain < 0):
            raise ValueError('psf_lite_contrast_gain must be finite and nonnegative')
        self.contrast_gain = contrast_gain
        self.encoder = Encoder(width)
        self.decoder = Decoder(width)

    def encoder_input(self, y):
        if not self.contrast_gain:
            return y
        # Two separable passes implement a 15x15 box. No zero border in the mean.
        local = F.avg_pool2d(y, (1, 15), 1, (0, 7), count_include_pad=False)
        local = F.avg_pool2d(local, (15, 1), 1, (7, 0), count_include_pad=False)
        return y + self.contrast_gain * (y - local)

    def forward(self, measurement, position=None):
        y = measurement.unsqueeze(1)
        return self.decoder(y, self.encoder(self.encoder_input(y), position))
