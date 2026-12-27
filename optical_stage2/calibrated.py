"""Native-stride, frozen Stage 1 likelihoods. No labels, image resizing or saved kernel cubes.

Only the compact [location, candidate, 64] template table crosses processes.
My_code_11 and My_code_12 both have a top-level data.py, so Global Basis runs
once per distinct sensor ROI in a fresh Python interpreter.
"""
from hashlib import sha256
import importlib.util
import json
from numbers import Integral
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import torch
import torch.nn.functional as F


def _sha(path):
    digest = sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(2**20), b''):
            digest.update(buf)
    return digest.hexdigest()


def _file(key, cfg):
    path = Path(cfg.get(key) or '').expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{key}: expected an existing .pt file, got {path}")
    return path


def _int(value, name, minimum=1):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _pair(value, name, minimum=1):
    if not hasattr(value, '__len__') or len(value) != 2:
        raise ValueError(f"{name} requires two integers, got {value!r}")
    return tuple(_int(v, name, minimum) for v in value)


def _ranker(basis, probe, device):
    spec = importlib.util.spec_from_file_location(
        '_stage1_match', basis/'optical_stage1'/'optical_match.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with torch.random.fork_rng(devices=[]):
        net = module.Ranker(probe['patch_size'])
    net.load_state_dict(probe['psf'], strict=True)
    loaded = sum(probe['psf'][name].numel() for name, _ in net.named_parameters())
    total = sum(p.numel() for p in net.parameters())
    print(f'[optical] loaded {loaded:,}/{total:,} Stage 1 PSF parameters (numel, strict)', flush=True)
    return net.eval().requires_grad_(False).to(device), module.template_features


def _cells(size, stride):
    return (size + stride - 1)//stride


def _locations(info):
    # Patch centre (zero-based) is n*stride + (stride-1)/2. Clamp only the
    # template query at the last partial cell to an actual sensor sample.
    def axis(size, start):
        step = info['stride']
        pos = torch.arange(_cells(size, step))*step + (step-1)*.5
        return pos.clamp_max(size-1) + start + 1
    yy, xx = torch.meshgrid(axis(info['h'], info['y']), axis(info['w'], info['x']), indexing='ij')
    return torch.stack((xx.flatten(), yy.flatten()), 1)


@torch.no_grad()
def _build(job):
    """Subprocess entry. Stream PSFs in bounded batches directly into the template encoder."""
    info = job['info']
    basis = Path(job['basis'])
    sys.path.insert(0, str(basis))
    from data import normalize_queries
    from run_basis import read_field_weights
    device = torch.device(job['device'])
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if any(_sha(Path(job[name])) != info[name+'_sha256'] for name in ('field', 'probe')):
        raise ValueError('Optical weights changed while generating templates; restart this run.')
    model, meta = read_field_weights(job['field'])
    model = model.eval().requires_grad_(False).to(device)
    probe = torch.load(job['probe'], map_location='cpu', weights_only=True)
    net, describe = _ranker(basis, probe, device)
    xy = _locations(info)
    depths = torch.tensor(probe['depths_m'], dtype=torch.float32)
    k, batch = len(depths), job['query_batch']
    block = max(1, batch//k)
    num = len(xy)
    result = torch.empty((num, k, 64), dtype=torch.float32, device=device)
    print(f'[templates] {num:,} native centres x {k} depths ({num*k:,} PSF queries)', flush=True)
    for i in range(0, num, block):
        pts = xy[i:i+block]
        for j in range(0, k, batch):
            zz = depths[j:j+batch]
            q = torch.empty((len(pts), len(zz), 3))
            q[:, :, :2] = pts[:, None]
            q[:, :, 2] = zz
            xyz = normalize_queries(q.flatten(0, 1), meta['sensor_hw'], meta['depth_range_m'])
            kernels = model(xyz.to(device))[:, 0]
            # Same per-PSF normalization and frequency features as optical_stage1.
            kernels = kernels / kernels.sum((-1, -2), keepdim=True)
            table, _ = describe(kernels.view(len(pts), len(zz), *kernels.shape[-2:]),
                                pts, zz.tolist(), meta['sensor_hw'], meta['depth_range_m'])
            result[i:i+len(pts), j:j+len(zz)] = net.encode_templates(table)
        if i//block % max(1, num//(20*block)) == 0 or i+block >= num:
            print(f'[templates] {min(num, i+block):,}/{num:,}', flush=True)
    codes = result.cpu()
    if not torch.isfinite(codes).all():
        raise ValueError("Global Basis or probe produced nonfinite template features")
    destination = Path(job['dst'])
    with NamedTemporaryFile(dir=destination.parent, suffix='.tmp', delete=False) as fh:
        temp = Path(fh.name)
    try:
        torch.save(dict(info=info, codes=codes), temp)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


class OpticalProbe:
    """Read-only PSF ranker. Keeps the most recently used template bank on the inference device."""

    def __init__(self, cfg, device):
        self.basis = Path(cfg.get('basis_dir') or
                          Path(__file__).resolve().parents[2]/'My_code_11'/'psf_global_basis').expanduser().resolve()
        match = self.basis/'optical_stage1'/'optical_match.py'
        if not match.is_file() or not (self.basis/'run_basis.py').is_file():
            raise FileNotFoundError(f"basis_dir={self.basis} must contain run_basis.py and optical_stage1/optical_match.py")
        self.field = _file('checkpoint', cfg)
        self.probe = _file('probe_checkpoint', cfg)
        self.cache = Path(cfg['cache_dir']).expanduser().resolve()
        self.batch = _int(cfg['optical_batch'], 'optical_batch')
        self.query_batch = _int(cfg['query_batch'], 'query_batch')
        self.stride = _int(cfg['stride'], 'stride')
        saved = torch.load(self.probe, map_location='cpu', weights_only=True)
        if not isinstance(saved, dict) or saved.get('version') != 1 or not {
            'psf', 'depths_m', 'patch_size', 'field_sha256'
        }.issubset(saved):
            raise ValueError("probe_checkpoint must point to optical_stage1/probe.pt")
        if saved['field_sha256'] != _sha(self.field):
            raise ValueError('checkpoint SHA-256 differs from the Global Basis used by probe_checkpoint')
        self.patch_size = _int(saved['patch_size'], 'probe.patch_size', 32)
        if self.stride > self.patch_size or (self.patch_size-self.stride) % 2:
            raise ValueError(f"stride={self.stride} must be <= Stage 1 patch_size={self.patch_size} with identical parity")
        meta = torch.load(self.field, map_location='cpu', weights_only=True)
        if not isinstance(meta, dict) or meta.get('field_variant') != 'global_sqrt_basis_v1':
            raise ValueError('checkpoint must point to a full Global Basis model saved by run_basis.py')
        self.sensor_hw = _pair(meta['sensor_hw'], 'checkpoint sensor_hw', 2)
        self.depths_m = list(map(float, saved['depths_m']))
        lo, hi = meta['depth_range_m']
        d = torch.tensor(self.depths_m)
        if not (len(d) >= 2 and (d.diff() > 0).all() and (d >= lo).all() and (d <= hi).all()):
            raise ValueError(f"probe_checkpoint depths must increase strictly within checkpoint range {lo}..{hi}")
        self.net, _ = _ranker(self.basis, saved, device)
        self.device = next(self.net.parameters()).device
        # Read text to canonicalise Windows/Unix line endings when replaying a run.
        code_hash = sha256(match.read_text(encoding='utf-8').encode()).hexdigest()
        self.signature = dict(version=1, field_sha256=saved['field_sha256'], probe_sha256=_sha(self.probe),
                              stride=self.stride, patch_size=self.patch_size, match_sha256=code_hash)
        self._info, self._codes = None, None

    def _templates(self, origin_yx, h, w):
        info = dict(self.signature, h=h, w=w, y=origin_yx[0], x=origin_yx[1])
        if self._info == info:
            return self._codes
        self._info, self._codes = None, None
        self.cache.mkdir(exist_ok=True, parents=True)
        key = sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
        dst = self.cache/f"templates_{key}.pt"
        if not dst.exists():
            print(f'[templates] first use of sensor ROI {origin_yx}, size {(h,w)}; caching to {dst}', flush=True)
            job = dict(info=info, field=str(self.field), probe=str(self.probe), basis=str(self.basis),
                       device=str(self.device), query_batch=self.query_batch, dst=str(dst))
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--build'],
                           input=json.dumps(job).encode(), check=True)
        record = torch.load(dst, map_location='cpu', weights_only=True)
        codes = record['codes']
        expected = (_cells(h,self.stride)*_cells(w,self.stride), len(self.depths_m), 64)
        if (record['info'] != info or codes.shape != expected or codes.dtype != torch.float32
                or not torch.isfinite(codes).all()):
            raise ValueError(f"Invalid template cache {dst}; remove this file to rebuild")
        self._codes = codes.to(self.device)
        self._info = info
        print(f'[templates] loaded {dst.name} {tuple(codes.shape)}', flush=True)
        return self._codes

    @torch.no_grad()
    def extract(self, y, origin_yx, sensor_hw):
        """[1,1,H,W] linear measurement -> [1,K+2,ceil(H/s),ceil(W/s)].

        Channels are raw logits in depths_m order, local population standard
        deviation and geometric fraction of the patch covered by the input ROI.
        """
        if y.ndim != 4 or y.shape[:2] != (1,1) or not y.is_floating_point() or y.device != self.device:
            raise ValueError(f"Expected a floating [1,1,H,W] measurement on {self.device}")
        if _pair(sensor_hw, 'sensor_hw') != self.sensor_hw:
            raise ValueError(f"sensor_hw={sensor_hw} differs from calibration {self.sensor_hw}; keep native sensor coordinates")
        origin = _pair(origin_yx, 'origin_yx', 0)
        h,w = y.shape[-2:]
        if min(h,w) < 1 or any(a+n > limit for a,n,limit in zip(origin,(h,w),self.sensor_hw)):
            raise ValueError(f"ROI {origin} + {(h,w)} lies outside sensor {self.sensor_hw}")
        if not torch.isfinite(y).all():
            raise ValueError("Optical probe requires finite linear measurements. Repair or mask invalid pixels before use.")
        s, p = self.stride, self.patch_size
        ny, nx = _cells(h,s), _cells(w,s)
        pad = (p-s)//2
        with torch.autocast(device_type=self.device.type, enabled=False):
            codes = self._templates(origin, h, w)
            padded = F.pad(y.float(), (pad, pad+nx*s-w, pad, pad+ny*s-h), mode='replicate')
            windows = padded[0,0].unfold(0,p,s).unfold(1,p,s)
            chunks = []
            for start in range(0, ny*nx, self.batch):
                ids = torch.arange(start, min(start+self.batch, ny*nx), device=self.device)
                rows, cols = ids//nx, ids%nx
                patches = windows[rows, cols][:, None]
                logits = self.net.score(self.net.encode_image(patches), codes[start:start+len(ids)])
                std = patches.std((-1,-2), unbiased=False)
                top, left = rows*s-pad, cols*s-pad
                height = (top+p).clamp_max(h) - top.clamp_min(0)
                width = (left+p).clamp_max(w) - left.clamp_min(0)
                fraction = (height*width).float()[:, None] / (p*p)
                chunks.append(torch.cat((logits, std, fraction), dim=1))
            return torch.cat(chunks).T.reshape(1,-1,ny,nx).contiguous()


if __name__ == '__main__' and sys.argv[1:] == ['--build']:
    _build(json.load(sys.stdin))
