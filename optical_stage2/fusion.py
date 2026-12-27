"""Full-frame fusion. All image and DA features are aligned to the native sensor ROI."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def resize(x, hw):
    return F.interpolate(x, size=hw, mode='bilinear', align_corners=False)


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                         nn.GroupNorm(4, o), nn.SiLU())


def _window_mean(x, patch, stride):
    # Same footprint as calibrated.OpticalProbe including the final partial cell.
    h, w = x.shape[-2:]
    p = (patch-stride)//2
    padded = F.pad(x, (p, p+(-w)%stride, p, p+(-h)%stride))
    horizontal = F.avg_pool2d(padded, (1,patch), (1,stride))
    return F.avg_pool2d(horizontal, (patch,1), (stride,1))


def _lattice(x, hw, stride, scale):
    """Resample from a stride-aligned grid, then drop padding on the bottom and right."""
    h, w = x.shape[-2:]
    return resize(x, (h*stride//scale, w*stride//scale))[..., :hw[0], :hw[1]]


class SceneFusion(nn.Module):
    """Scene geometry first, local depth evidence where reliable, one common decoder."""
    def __init__(self, cfg, feature_channels, depths, patch_size):
        super().__init__()
        self.stride, self.patch = cfg['stride'], patch_size
        if self.stride % 8 or not 8 <= self.stride <= self.patch or (self.patch-self.stride)%2:
            raise ValueError('stride must be a multiple of 8, <= the stage1 patch size, with equal parity')
        self.near = float(cfg['depth_min'])
        self.span = float(cfg['depth_max'])-self.near
        self.floor = float(cfg['texture_floor'])
        if self.floor <= 0 or not 0 < self.near < self.near+self.span:
            raise ValueError('Require texture_floor > 0 and 0 < depth_min < depth_max')
        if len(depths) < 2 or min(depths) < self.near-1e-6 or max(depths) > self.near+self.span+1e-6:
            raise ValueError('probe.pt candidates must be in [depth_min,depth_max]. Use a matching stage1 run.')
        z = torch.as_tensor(depths, dtype=torch.float32)
        self.register_buffer('depths', z[None, :, None, None], persistent=False)
        # DPT context and all 64 native grayscale samples inside each 8x8 cell.
        self.context = nn.Sequential(nn.Conv2d(feature_channels, 16, 1), nn.GroupNorm(4,16), nn.SiLU())
        self.native = nn.Sequential(nn.Conv2d(64, 16, 1), _block(16,16))
        self.scene = nn.Sequential(_block(33,32), _block(32,32))
        self.base_adjust = nn.Conv2d(32, 1, 1)
        self.evidence = nn.Sequential(_block(len(depths)+6, 16), _block(16,16))
        self.gate = nn.Conv2d(16,1,1)
        self.detail = nn.Sequential(_block(32+16+2,24), nn.Conv2d(24, 2, 1))
        # Geometry-guided learned resampling, same boundary rule over the entire image.
        self.flow = nn.Sequential(nn.Conv2d(32, 32, 1), nn.PixelShuffle(4))
        for layer in (self.base_adjust, self.detail[-1], self.flow[0]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.5)

    def _optics(self, optical, observed):
        logits = optical[:, :-2].float()
        prob = logits.softmax(1)
        mean = (prob*self.depths).sum(1, keepdim=True)
        peak, second = prob.topk(2, dim=1).values.chunk(2,1)
        entropy = -(prob*prob.clamp_min(1e-30).log()).sum(1, keepdim=True)/math.log(prob.shape[1])
        std, inside = optical[:, -2:-1].float(), optical[:, -1:].float()
        coverage = _window_mean(observed.float(), self.patch, self.stride)
        contrast = std/(std + self.floor)
        # Do not turn the mean of a uniform distribution into an optical anchor.
        quality = coverage * contrast * (1-entropy).clamp(0, 1).sqrt()
        desc = torch.cat((prob, (mean-self.near)/self.span, peak, peak-second,
                          entropy, contrast, inside), 1)
        features = self.evidence(desc)
        gate_logits = self.gate(features).float()
        weight = quality * gate_logits.sigmoid()
        return features, weight, mean, gate_logits

    def forward(self, y, observed, da, dpt, optical, *, disable_optics=False):
        h,w = y.shape[-2:]
        height, width = h+(-h)%8, w+(-w)%8
        grid = (height//8, width//8)
        raw = F.pad(y, (0, width-w, 0, height-h), mode='replicate')
        # Area coordinates of DPT correspond to the unpadded ROI, not the last full stride.
        def project(x):
            if (h, w) == (height, width):
                return resize(x, grid)
            def axis(n, size):
                return 2*(torch.arange(size, device=y.device, dtype=torch.float32)+.5)*8/n-1
            yy,xx = torch.meshgrid(axis(h,grid[0]), axis(w,grid[1]), indexing='ij')
            loc = torch.stack((xx,yy), dim=-1)[None]
            return F.grid_sample(x.float(), loc, padding_mode='border', align_corners=False)
        prior = (project(da)-self.near)/self.span
        rec = self.native(F.pixel_unshuffle(raw, 8))
        scene = self.scene(torch.cat((project(self.context(dpt)), rec, prior), 1))
        # Keep the DA units and provide a trainable correction even for a biased DA prior.
        latent = torch.logit(prior.clamp(.01,.99)) + self.base_adjust(scene).float()
        base = latent.sigmoid()
        features, gate, local_m, gate_logits = self._optics(optical, observed)
        if disable_optics:
            gate = torch.zeros_like(gate)
        lift = lambda x: _lattice(x, grid, self.stride, 8)
        a = lift(gate)
        moment = lift(gate*(local_m-self.near)/self.span)
        weighted = lift(features * gate)
        # Interpolate the weighted depth so unreliable neighbours cannot move a good anchor.
        detail = self.detail(torch.cat((scene, weighted, moment-a*base, a), 1)).float()
        mask = torch.sigmoid(detail[:, :1]) * a
        fused = base + detail[:, :1].sigmoid()*(moment-a*base)
        # A detail residual conditional on local reliability. Zero contribution when disabled.
        fused = fused + mask * detail[:, 1:].tanh() * fused * (1.-fused)
        flow = self.flow(scene).float().tanh()  # half-resolution offsets, <= one coarse cell
        rows = torch.arange(height//2, device=y.device, dtype=torch.float32)
        cols = torch.arange(width//2, device=y.device, dtype=torch.float32)
        yy,xx = torch.meshgrid(rows, cols, indexing='ij')
        gx = (xx[None]+.5+4*flow[:,0])*(4./width)-1
        gy = (yy[None]+.5+4*flow[:,1])*(4./height)-1
        sampling = torch.stack((gx,gy), dim=-1)
        def decode(value):
            half = F.grid_sample(value.float(), sampling, padding_mode='border', align_corners=False)
            return self.near + self.span * resize(half, (height,width))[..., :h,:w]
        return dict(depth=decode(fused), base=decode(base), local_m=local_m, gate=gate,
                    gate_logits=gate_logits, optical_weight=mask)


@torch.no_grad()
def window_rmse(gt, valid, local_m, patch, stride):
    # Accumulating 128² raw moments in float32 can create a spurious ~0.18 m
    # spread even on a constant 8.8 m plane. Use double precision before squaring.
    mass = _window_mean(valid.double(), patch, stride)
    denom = mass.clamp_min(1./(patch*patch))
    clean = torch.where(valid, gt, 0.).double()
    mean = _window_mean(clean, patch, stride)/denom
    var = (_window_mean(clean.square(), patch, stride)/denom-mean.square()).clamp_min(0)
    return mass.float(), (var + (mean-local_m).square()).sqrt().float()


def objective(net, result, gt, valid, c):
    from metrics import loss_terms
    gt = torch.where(valid, gt.float(), 0.)
    terms = loss_terms(result['depth'][:,0], gt[:,0], valid[:,0], c)
    loss_base = ((result['base']-gt).abs()*valid).sum()/valid.sum()
    # Labels enter only this function. Do not force a single depth on mixed-depth windows.
    with torch.no_grad():
        mass, rmse = window_rmse(gt, valid, result['local_m'], net.patch, net.stride)
        target = torch.exp(-rmse / c['gate_tolerance_m'])
    gate_error = F.binary_cross_entropy_with_logits(result['gate_logits'], target, reduction='none')
    loss_gate = (mass*gate_error).sum()/mass.sum().clamp_min(1./(net.patch**2))
    terms.update(base_l1=loss_base, gate_bce=loss_gate)
    terms['loss'] = terms['loss'] + c['base_weight']*loss_base + c['gate_weight']*loss_gate
    return terms
