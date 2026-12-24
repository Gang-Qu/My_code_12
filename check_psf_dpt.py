"""运行 python check_psf_dpt.py，比较同一组合成训练样本上的学习情况。

2 m 和 5 m 各用一个固定方向的双点核。源像素按深度投影，跨界光强相加。
验证集使用独立纹理、曲线和留出的窗口位置。此自检没有使用实拍 PSF，
也没有模拟遮挡、噪声或空间像差，不能据此推断真实距离精度。
两者固定更新步数，默认采用同一学习率。只想快速自检时可将 SEEDS 设为 (41,)。

boundary_mae_m 统计 11×11 邻域内有深度跳变的像素，plane_mae_m 统计其余像素。
jump_gradient_mae_m 衡量真实台阶处的梯度误差，other_gradient_mae_m 衡量
同一平面上的虚假梯度。jump_abs_gradient_ratio 为台阶幅值比，理想值为 1。
"""
import torch
from torch.nn import functional as F

from metrics import EpochStats, loss_terms
from model import DepthModel
from settings import SETTINGS
from train import add_corr_terms, optimizer_for


SEEDS, STEPS, BATCH = (41, 17, 83), 240, 4
LR_CORR, LR_DPT = 3e-4, 3e-4
H, W = 48, 64
SENSOR_HW = (6*H, 8*W)
BACKENDS = ('psf_corr', 'psf_dpt')


def project(texture, near):
    """Source-centred shifts of ±5 and 3×3 lobes, with a six-pixel guard band."""
    a, b = texture * near, texture * ~near
    horizontal = a[:, 5:-5, :-10] + a[:, 5:-5, 10:]
    vertical = b[:, :-10, 5:-5] + b[:, 10:, 5:-5]
    return F.avg_pool2d((horizontal + vertical)[:, None] * .5, 3, 1)[:, 0]


def samples(n, generator):
    y = (torch.arange(-6, H+6) + .5) / H - .5
    x = (torch.arange(-6, W+6) + .5) / W - .5
    offset, slope, curve, swap = torch.rand(4, n, 1, 1, generator=generator) - .5
    edge = .38*offset + .65*slope*y[:, None] + curve*(y[:, None]**2 - 1/12)
    near = (x < edge) ^ (swap > 0)
    texture = torch.rand(near.shape, generator=generator)
    return project(texture, near), torch.where(near[:, 6:-6, 6:-6], 2., 5.)


def positions(held_out):
    return [(r*H, s*W) for r in range(6) for s in range(8) if (r+s) % 2 == held_out]


@torch.no_grad()
def evaluate(net, cfg, seed):
    origins = positions(True)
    y, gt = samples(len(origins), torch.Generator().manual_seed(seed + 1))
    net.eval()
    pred = torch.cat([net.forward_tiles(y[i:i+BATCH], origins[i:i+BATCH], SENSOR_HW)
                      for i in range(0, len(y), BATCH)])
    stats = EpochStats(cfg).update(pred.numpy(), gt.numpy(), (gt > 0).numpy())
    z = gt[:, None]
    boundary = (F.max_pool2d(z, 11, 1, 5) + F.max_pool2d(-z, 11, 1, 5))[:, 0] > 0
    error = (pred - gt).abs()
    return dict(mae_m=stats['mae_m'], boundary_mae_m=error[boundary].mean().item(),
                plane_mae_m=error[~boundary].mean().item(),
                **{k: stats['detail'][k] for k in ('jump_gradient_mae_m', 'other_gradient_mae_m',
                                                    'jump_abs_gradient_ratio')})


def run(backend, seed):
    torch.manual_seed(seed)
    cfg = dict(SETTINGS, device='cpu', depth_backend=backend, checkpoint=None,
               depth_min=.6, depth_max=9., psf_depth_bins=43, psf_noise_floor=.01,
               psf_corr_width=16, psf_corr_lags=[2, 3, 5, 7], psf_dpt_width=32,
               checkpoint_psf_corr_activations=False, checkpoint_psf_dpt_activations=False,
               lr_psf_corr=LR_CORR, lr_psf_dpt=LR_DPT, psf_dpt_use_corr=True, psf_flat_threshold_m=.02,
               psf_flat_weight=.3, psf_multiscale_weight=.25, psf_bin_weight=.1,
               psf_texture_weight=0., use_coordinate_prior=True, phase_mask_mode='fixed',
               spatial_mode='tiles', use_refiner=False, use_global_depth=False,
               freeze_encoder=False, freeze_psf_corr=False, freeze_psf_dpt=False,
               depth_l1_weight=1., depth_edge_weight=.1, overlap_loss_weight=0., amp=False)
    net = DepthModel(cfg)
    opt = optimizer_for(net, cfg)
    stream = torch.Generator().manual_seed(seed)
    coords = positions(False)
    print(f'{backend} CPU FP32 seed={seed} batch={BATCH} updates={STEPS} '
          f'lr={opt.param_groups[0]["lr"]}', flush=True)
    for step in range(STEPS + 1):
        if step in (0, STEPS//2, STEPS):
            result = evaluate(net, cfg, seed)
            print(f'  step={step} ' + ' '.join(f'{k}={v:.4f}' for k, v in result.items()), flush=True)
        if step == STEPS:
            return result
        net.train()
        y, gt = samples(BATCH, stream)
        origins = [coords[i] for i in torch.randint(len(coords), (BATCH,), generator=stream).tolist()]
        valid = gt > 0
        opt.zero_grad(set_to_none=True)
        pred, aux = net.forward_tiles(y, origins, SENSOR_HW, return_aux=True)
        terms = loss_terms(pred, gt, valid, cfg)
        add_corr_terms(terms, pred, gt, valid, aux, cfg)
        terms['loss'].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()


def main():
    torch.set_num_threads(2)
    results = {name: [] for name in BACKENDS}
    for seed in SEEDS:
        for name in BACKENDS:
            results[name].append(run(name, seed))
    for name in BACKENDS:
        rows = results[name]
        means = {k: sum(row[k] for row in rows)/len(rows) for k in rows[0]}
        print(f'{name} mean ({len(rows)} seeds) ' + ' '.join(f'{k}={v:.4f}' for k, v in means.items()))


if __name__ == '__main__':
    main()
