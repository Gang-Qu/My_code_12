"""Time one native overlapping training pair. No data, downloads or model files needed."""
import gc
from statistics import median
from time import perf_counter

import torch

from metrics import loss_terms, make_amp
from model import DepthModel
from settings import SETTINGS
from tile_training import overlap_loss
from train import add_corr_terms, optimizer_for


BACKENDS = ('psf_lite', 'psf_corr', 'psf_dpt', 'da', 'yolo')
CUDA_WARMUP, CUDA_STEPS = 5, 20
CPU_WARMUP, CPU_STEPS = 1, 3


def benchmark(backend, device):
    cuda = device.type == 'cuda'
    warmup, steps = (CUDA_WARMUP, CUDA_STEPS) if cuda else (CPU_WARMUP, CPU_STEPS)
    c = dict(SETTINGS, device=str(device), depth_backend=backend, spatial_mode='tiles',
             freeze_encoder=False, use_global_depth=False, use_refiner=False,
             checkpoint=None, batch_size=2, use_coordinate_prior=True)
    c['freeze_' + backend] = False
    h, w = c['tile_hw']
    dx = w - c['overlap_hw'][1]
    if not 0 < dx < w:
        raise ValueError('This benchmark requires 0 < overlap_hw[1] < tile_hw[1]')
    starts = [(0, 0), (0, dx)]
    shape = max(3672, h), max(5496, w+dx)
    torch.manual_seed(c['seed'])
    scene = torch.rand(h, w+dx, device=device)
    y = torch.stack([scene[:, x:x+w] for _, x in starts])
    gt, valid = 1 + 5*y, torch.ones_like(y, dtype=torch.bool)
    net = DepthModel(c, load_pretrained=False).to(device).train()
    opt = optimizer_for(net, c)
    amp, dtype, scaler = make_amp(c, device)
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for step in range(warmup + steps):
        t = perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
            if backend in ('psf_corr', 'psf_dpt'):
                pred, aux = net.forward_tiles(y, starts, shape, return_aux=True)
            else:
                pred = net.forward_tiles(y, starts, shape)
        terms = loss_terms(pred, gt, valid, c)
        if backend in ('psf_corr', 'psf_dpt'):
            add_corr_terms(terms, pred, gt, valid, aux, c)
        loss = terms['loss'] + c['overlap_loss_weight'] * overlap_loss(pred, valid, starts)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=not amp)
        scaler.step(opt)
        scaler.update()
        if cuda:
            torch.cuda.synchronize(device)
        if step >= warmup:
            samples.append(1e3 * (perf_counter() - t))
    peak = f' peak_allocated={torch.cuda.max_memory_allocated(device)/2**20:.0f} MiB' if cuda else ''
    print(f'{backend}: parameters={sum(p.numel() for p in net.parameters()):,} '
          f'input=2x{h}x{w} amp={dtype if amp else False} warmup={warmup} steps={steps} '
          f'median={median(samples):.1f} ms/update{peak}', flush=True)


if __name__ == '__main__':
    device = torch.device(SETTINGS['device'] if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        torch.set_num_threads(2)
    print('Synthetic training pairs only, random initialization, no I/O or evaluation.',
          torch.cuda.get_device_name(device) if device.type == 'cuda' else device, flush=True)
    for name in BACKENDS:
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        try:
            benchmark(name, device)
        except ImportError as exc:
            if name != 'yolo':
                raise
            print(f'{name} skipped: {exc}', flush=True)
