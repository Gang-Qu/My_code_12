"""Optional training-only, continuous-depth Global Basis sensor loss."""
import hashlib
import importlib
import math
from numbers import Integral
from pathlib import Path
import sys
import warnings

import torch
from torch.nn import functional as F


DEFAULTS = dict(
    basis_root=str(Path(__file__).resolve().parents[2]/'My_code_11'/'psf_global_basis'),
    basis_checkpoint='', physics_roi_hw=[128,128], physics_rois=2,
    physics_block_hw=[1,1], physics_tile_pixels=4096, physics_texture_min=.005,
    physics_probe_m=.1, physics_check_mae=.001,
)


def _import_basis(directory):
    """Initialize once before workers. Both repositories have a top-level data.py."""
    root = Path(directory).expanduser().resolve()
    probe = root/'encoding_probe'
    for file in (root/'run_basis.py', probe/'joint_operator.py'):
        if not file.is_file():
            raise FileNotFoundError(f'basis_root={root}: missing {file}. Use My_code_11/psf_global_basis.')
    names = {file.stem for file in root.glob('*.py')} | {'joint_operator'}
    saved = {name:sys.modules[name] for name in names if name in sys.modules}
    prev = sys.path[:]
    try:
        for name in saved:
            del sys.modules[name]
        sys.path[:0] = [str(root),str(probe)]
        basis = importlib.import_module('run_basis')
        operator = importlib.import_module('joint_operator')
        return basis, operator.JointProjector
    finally:
        sys.path[:] = prev
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


class _Project(torch.autograd.Function):
    """Hold one source patch, never a full PSF bank. Only depth is optimized."""
    @staticmethod
    def forward(ctx, z, x, op):
        ctx.op = op
        ctx.save_for_backward(z, x)
        with torch.autocast(z.device.type, enabled=False):
            return op.forward(x, z)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        z, x = ctx.saved_tensors
        with torch.autocast(z.device.type, enabled=False):
            _, dz = ctx.op.vjp(x, z, dy.float().contiguous())
        return dz, None, None


def _pair(v, key, lo=1):
    if not isinstance(v,(list,tuple)) or len(v)!=2 or any(
            not isinstance(a, Integral) or isinstance(a,bool) or a < lo for a in v):
        raise ValueError(f'{key}={v!r}: expected two integers >= {lo}')
    return tuple(map(int,v))


def _box_sum(a,h,w):
    # All valid windows in O(BHW) without allocating [B,H,W,kh,kw].
    v = F.pad(a.cumsum(-1,dtype=a.dtype).cumsum(-2,dtype=a.dtype),(1,0,1,0))
    return (v[:,h:,w:]-v[:,:-h,w:])-(v[:,h:,:-w]-v[:,:-h,:-w])


class PhysicsLoss:
    """Project clean, co-registered source intensities with a frozen PSF field.

    starts_yx is absolute zero-based detector geometry. Source windows include
    the complete asymmetric PSF halo. Only central detector samples are scored.
    """
    def __init__(self,c,device):
        cfg = {**DEFAULTS, **c}
        self.roi = _pair(cfg['physics_roi_hw'],'physics_roi_hw')
        self.block = _pair(cfg['physics_block_hw'],'physics_block_hw')
        for name in ('physics_tile_pixels','physics_rois'):
            if type(cfg[name]) is not int or cfg[name]<1:
                raise ValueError(f'{name} must be a positive integer')
        self.tile = cfg['physics_tile_pixels']
        self.count = cfg['physics_rois']
        self.texture = cfg['physics_texture_min']
        self.limit = cfg['physics_check_mae']
        self.probe = cfg['physics_probe_m']
        for key in ('physics_texture_min','physics_check_mae','physics_probe_m'):
            value = cfg[key]
            if key=='physics_check_mae' and value is None:
                continue
            if type(value) not in (int,float) or not 0 <= value < math.inf:
                raise ValueError(f'{key} must be nonnegative and finite')
        ckpt = Path(cfg['basis_checkpoint']).expanduser()
        if not ckpt.is_file():
            raise FileNotFoundError(f"basis_checkpoint={ckpt}: set the Global Basis .pt used to simulate train_y")
        digest = hashlib.sha256()
        with ckpt.open('rb') as file:
            for block in iter(lambda:file.read(2**20), b''):
                digest.update(block)
        self.sha256 = digest.hexdigest()
        module,self.projector = _import_basis(cfg['basis_root'])
        with torch.random.fork_rng(devices=[]):
            model,ck = module.read_field_weights(ckpt)
        self.model = model.to(device=device,dtype=torch.float32).eval().requires_grad_(False)
        self.device = self.model.mean.device
        self.ck = {k:ck[k] for k in ('sensor_hw','kernel_hw','depth_range_m')}
        self.sensor = _pair(ck['sensor_hw'],'basis.sensor_hw',2)
        kh,kw = _pair(ck['kernel_hw'],'basis.kernel_hw')
        self.near,self.far = map(float,ck['depth_range_m'])
        if not 0 < self.near < self.far < math.inf:
            raise ValueError('Invalid Global Basis depth_range_m')
        # For source scatter, detector q receives sources q+(k//2)-j, j=0..k-1.
        self.halo = (kh-1-kh//2, kw-1-kw//2)
        self.source_hw = (self.roi[0]+kh-1, self.roi[1]+kw-1)
        self.warned = False

    def validate_optics(self,tags):
        """Validate a simulator TIFF optical_config_v1 before training."""
        if tags is None:
            if not self.warned:
                warnings.warn('Missing optical_config_v1. Verify clean intensity, PSF, ROI, continuous depth '
                              'and physics_block_hw using the GT closure error.', stacklevel=2)
                self.warned = True
            return
        if not isinstance(tags,dict):
            raise ValueError('optical_config_v1 must be a dictionary')
        expected = dict(checkpoint_sha256=self.sha256, sensor_hw=self.sensor,
                        kernel_hw=tuple(self.ck['kernel_hw']), depth_range_m=(self.near,self.far),
                        scene_block_hw=self.block, scene_depth_step_m=0., scene_output_format='float32')
        for k, want in expected.items():
            got = tags.get(k)
            if isinstance(want,tuple) and isinstance(got,list):
                got = tuple(got)
            if got is not None and got != want:
                raise ValueError(f'optical_config_v1.{k}={got!r}; required {want!r} for physics loss')
        if tags.get('throughput_sha256'):
            raise ValueError('throughput_sha256 is set. This loss requires simulation without a throughput table.')

    @torch.no_grad()
    def _select(self,x,y,z,valid,rng):
        h,w = self.source_hw
        usable = (valid & torch.isfinite(z) & (z>=self.near) & (z<=self.far)
                  & torch.isfinite(x) & (x>=0) & torch.isfinite(y))
        candidates = _box_sum((~usable).int(),h,w)==0
        if self.texture:
            # Mean absolute native gradient in the clean detector-aligned core.
            r,s = self.roi
            top,left = self.halo
            a = torch.where(usable,x,0.)
            a = a[:, top:top+x.shape[1]-h+r, left:left+x.shape[2]-w+s]
            energy = torch.zeros_like(candidates,dtype=x.dtype)
            if r>1:
                energy += _box_sum(a.diff(dim=1).abs(),r-1,s)
            if s>1:
                energy += _box_sum(a.diff(dim=2).abs(),r,s-1)
            candidates &= energy >= self.texture*max(1,(r-1)*s+r*(s-1))
        ids = candidates.reshape(-1).nonzero().flatten()
        picks = rng.sample(range(ids.numel()),min(ids.numel(),self.count))
        rows,cols = candidates.shape[-2:]
        result = []
        for v in ids[picks].tolist():
            row,left = divmod(v,cols)
            i,top = divmod(row,rows)
            result.append((i,top,left))
        return result

    def __call__(self,pred,clean,measured,gt,valid,starts_yx,sensor_hw,rng):
        if tuple(sensor_hw)!=self.sensor:
            raise ValueError(f'sensor_hw={sensor_hw} differs from basis.sensor_hw={self.sensor}')
        if pred.ndim!=3 or valid.dtype!=torch.bool or len(starts_yx)!=len(pred):
            raise ValueError('Expected [B,H,W], boolean valid and B absolute window starts')
        for a in (pred,clean,measured,gt,valid):
            if a.device!=self.device or a.shape!=pred.shape:
                raise ValueError(f'Physics inputs must share shape {tuple(pred.shape)} and device {self.device}')
        h,w = self.source_hw
        if h>pred.shape[1] or w>pred.shape[2]:
            raise ValueError(f'physics_roi_hw={self.roi} + PSF halo requires {(h,w)} in each '
                             f'{tuple(pred.shape[1:])} window. Reduce physics_roi_hw.')
        origins = [_pair(o,'starts_yx',0) for o in starts_yx]
        if any(y+pred.shape[1]>sensor_hw[0] or x+pred.shape[2]>sensor_hw[1] for y,x in origins):
            raise ValueError('Training window outside Global Basis sensor_hw')
        with torch.autocast(pred.device.type,enabled=False):
            x,y,z = (a.detach().float() for a in (clean,measured,gt))
            selected = self._select(x,y,z,valid,rng)
            if not selected:
                return pred.flatten()[:0].float().sum(),dict(rois=0)
            top,left = self.halo
            core = (slice(top,top+self.roi[0]),slice(left,left+self.roi[1]))
            losses,checks,clipped = [],[],[]
            stats = dict(rois=len(selected))
            for i,u,v in selected:
                oy,ox = origins[i]
                origin_xy = (ox+v+1,oy+u+1)
                op = self.projector(self.model,self.ck,(h,w),origin_xy,self.device,self.block,self.tile)
                sl = (i,slice(u,u+h),slice(v,v+w))
                image,truth,target = x[sl],z[sl],y[sl][core]
                prediction = pred[sl].float()
                clipped.append(((prediction<self.near)|(prediction>self.far)).float().mean())

                def error(depth):
                    return (op.forward(image,depth)[core]-target).abs().mean()

                closure = float(error(truth))
                if not math.isfinite(closure) or (self.limit is not None and closure>self.limit):
                    raise ValueError(f'Global Basis GT closure MAE {closure:.6g} at source origin_xy={origin_xy} '
                                     f'exceeds physics_check_mae={self.limit}. Check linear clear gray, '
                                     'ROI/resize, PSF checkpoint, block size, depth units and camera/throughput.')
                checks.append(closure)
                if self.probe:
                    for k,offset in (('minus',-self.probe),('plus',self.probe)):
                        stats[f'probe_{k}_mae'] = float(error((truth+offset).clamp(self.near,self.far)))
                    self.probe = 0.
                estimate = _Project.apply(prediction.clamp(self.near,self.far),image,op)
                losses.append((estimate[core]-target).abs().mean())
            loss = torch.stack(losses).mean()
            stats.update(gt_mae=sum(checks)/len(checks), pred_mae=float(loss.detach()),
                         clipped_fraction=float(torch.stack(clipped).mean()))
            return loss,stats
