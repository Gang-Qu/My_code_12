"""合成双点方向自检。两模型使用相同训练样本，平面测试只改变纹理和双点方向。

运行 python check_psf_corr.py。偏差是预测减真值，所有输出单位均为米。
无纹理时两个深度的测量完全相同，无法仅靠测量区分。结果不能代替实拍评估。
"""
import torch
from torch.nn import functional as F

from check_psf_contrast import pair, HW, ORIGINS
from metrics import loss_terms
from model import DepthModel
from settings import SETTINGS
from tile_training import overlap_loss
from train import add_corr_terms, optimizer_for


SEEDS, STEPS = (41, 17, 83), 360


def fit(backend, seed, data_state=None):
    torch.manual_seed(seed)
    c = dict(SETTINGS, device='cpu', depth_backend=backend, checkpoint=None,
             psf_lite_width=16, lr_psf_lite=3e-4, psf_lite_contrast_gain=4,
             psf_corr_width=16, lr_psf_corr=3e-4, psf_corr_lags=[2, 3, 5, 7],
             checkpoint_psf_lite_activations=False, checkpoint_psf_corr_activations=False,
             depth_min=.6, depth_max=9., psf_depth_bins=43, psf_noise_floor=.01,
             psf_flat_threshold_m=.02, psf_flat_weight=.3, psf_multiscale_weight=.25,
             psf_bin_weight=.1, amp=False,
             spatial_mode='tiles', phase_mask_mode='fixed', use_coordinate_prior=True,
             freeze_encoder=False, freeze_psf_lite=False, freeze_psf_corr=False,
             use_refiner=False, use_global_depth=False, psf_texture_weight=0.,
             depth_l1_weight=1., depth_edge_weight=.1, overlap_loss_weight=.05)
    model = DepthModel(c).train()
    opt = optimizer_for(model, c)
    # Replay the original psf_lite stream regardless of model initialization cost.
    if data_state is None:
        data_state = torch.get_rng_state()
    gen = torch.Generator().set_state(data_state)
    for _ in range(STEPS):
        y, gt = pair('cpu', gen)
        valid = torch.ones_like(gt, dtype=torch.bool)
        opt.zero_grad(set_to_none=True)
        if backend == 'psf_corr':
            pred, aux = model.forward_tiles(y, ORIGINS, HW, return_aux=True)
            terms = loss_terms(pred, gt, valid, c)
            add_corr_terms(terms, pred, gt, valid, aux, c)
        else:
            pred = model.forward_tiles(y, ORIGINS, HW)
            terms = loss_terms(pred, gt, valid, c)
        loss = terms['loss'] + c['overlap_loss_weight'] * overlap_loss(pred, valid, ORIGINS)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return model.eval(), data_state


@torch.no_grad()
def evaluate(model, seed):
    gen = torch.Generator().manual_seed(seed + 1)
    y, gt = zip(*(pair('cpu', gen) for _ in range(16)))
    pred = model.forward_tiles(torch.cat(y), ORIGINS * len(y), HW)
    print(f'heldout_tile_MAE={(pred - torch.cat(gt)).abs().mean():.4f}')
    x = torch.rand(32, *HW, generator=gen)

    def planes(texture):
        for axis in (2, 1):
            stamp = (texture.roll(5, axis) + texture.roll(-5, axis)) / 2
            y = F.avg_pool2d(stamp[:, None], 3, 1, 1)[:, 0]
            yield model.forward_tiles(y, [(0, 0)] * len(y), HW)

    for gain in (1., .25, 0.):
        errors = [p[:, 10:-10, 10:-10] - z
                  for p, z in zip(planes(.5 + gain * (x - .5)), (2, 5))]
        print(f'contrast={gain:.2f} MAE={torch.stack(errors).abs().mean():.4f} '
              f'bias_2m={errors[0].mean():+.4f} bias_5m={errors[1].mean():+.4f}')
    base = .5 + .5 * (x - .5)
    sign = torch.tensor([1, -1] * 16)[:, None, None]
    edge = sign * torch.where(torch.arange(HW[1]) >= HW[1] // 2, .18, -.18)
    for z, p, q in zip((2, 5), planes(base), planes(base + edge)):
        delta = (q - p)[:, 10:-10, 56:80]
        print(f'albedo_only_{z}m mean_abs_change={delta.abs().mean():.4f} bias={delta.mean():+.4f}')


def run(seed):
    torch.set_num_threads(2)
    state = None
    for backend in ('psf_lite', 'psf_corr'):
        print(f'CPU FP32 seed={seed} backend={backend} steps={STEPS} units=m', flush=True)
        model, state = fit(backend, seed, state)
        evaluate(model, seed)


if __name__ == '__main__':
    for value in SEEDS:
        run(value)
