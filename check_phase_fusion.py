"""运行 python check_phase_fusion.py，比较相同随机初值下两种 phase 网络。

CPU，FP32，冻结随机初始化的 DA ViT-S 编码器，训练 DPT、位置投影和可选融合层。
为单独比较架构，关闭粗深度辅助损失。默认 4×4、96×128 便于快速自检。
两组共享训练帧、留出验证帧、固定掩码及相同的整图损失。验证集按台阶两侧
交换深度配对，每对纹理独立，使各位置的近远样本恰好等量。任意 2～5 m 常量
预测的 MAE 都是 1.5 m。全程不读取用户数据和权重。示例只含两种平移不变
双瓣核和随机纹理，不模拟遮挡、实拍噪声或像差。
短程对照只能验证优化流程和这个简化场景的误差，无法推断实拍性能。
known_doublet 使用已知间距、方向、两种深度直接判断。这项自检确认测量中
存在可用线索，不参与训练，也不适用于未知核或连续深度实拍。

boundary_mae_m 统计 11×11 邻域有台阶的像素，plane_mae_m 统计其余像素。
jump_abs_gradient_ratio 是相邻台阶的绝对梯度幅值比，噪声也可能使其增大。
plateau_step_m 是每帧远平面平均预测减去近平面平均预测，真值为 3 m。
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn import functional as F

import sampling
from metrics import EpochStats, loss_terms
from model import DepthModel
from psf_correlation import SparseCorrelation
from settings import SETTINGS, validate_spatial
from train import optimizer_for


SEEDS = (41, 17, 83)
STEPS, VALID_FRAMES = 120, 8
HEIGHT, WIDTH = 96, 128
GRID_XY = [4, 4]
LR_DECODER, LR_FUSION = 1e-4, 1e-3
ARCHITECTURES = ('legacy', 'fusion')


def samples(count, seed, *, balanced=False):
    """Accumulate intensities from source masks, including light crossing the step."""
    gen = torch.Generator().manual_seed(seed)
    # Each unit-sum 17x17 kernel contains two equal lobes separated by ten pixels.
    radius = 8
    t = torch.arange(-radius, radius + 1, dtype=torch.float32)
    horizontal = torch.exp(-.5 * t[:, None].square()) * (
        torch.exp(-.5 * (t - 5).square()) + torch.exp(-.5 * (t + 5).square()))
    kernels = torch.stack((horizontal, horizontal.T))[None] / horizontal.sum()
    y = (torch.arange(-radius, HEIGHT + radius) + .5) / HEIGHT - .5
    x = (torch.arange(-radius, WIDTH + radius) + .5) / WIDTH - .5
    offset, slope, curve = torch.rand(3, count, 1, 1, generator=gen) - .5
    edge = .42*offset + .64*slope*y[:, None] + curve*(y[:, None].square() - 1/12)
    swap = torch.randperm(count, generator=gen)[:, None, None] % 2 == 1
    near = (x < edge) ^ swap
    if balanced:
        if count < 2 or count % 2:
            raise ValueError('VALID_FRAMES must be a positive even number for paired evaluation')
        near[count//2:] = ~near[:count//2]
    gray = torch.rand(near.shape, generator=gen)
    sources = torch.stack((gray * near, gray * ~near), dim=1)
    # The kernels are centrosymmetric. Valid convolution discards the guard band.
    measurement = F.conv2d(sources, kernels)[:, 0]
    truth = torch.where(near[:, radius:-radius, radius:-radius], 2., 5.)
    return measurement, truth


@torch.no_grad()
def check_signal(validation):
    """This control knows the synthetic PSFs, unlike the trained models."""
    y, truth = validation
    _, corr = SparseCorrelation(lags=(5,), noise_floor=.01)(y[:, None])
    # At scale 2 and lag 5, compare horizontal vs vertical 10-pixel displacements.
    score = corr[:, 1:2] - corr[:, 2:3]
    score = F.interpolate(score, scale_factor=4, mode='bilinear', align_corners=False)
    pred = torch.where(score[:, 0, :HEIGHT, :WIDTH] > 0, 2., 5.)
    return (pred == truth).float().mean().item()


@torch.no_grad()
def evaluate(net, cfg, validation):
    net.eval()
    y, gt = validation
    pred = torch.stack([net.forward_frame(frame, chunk=cfg['batch_size']) for frame in y])
    stats = EpochStats(cfg).update(pred.numpy(), gt.numpy(), (gt > 0).numpy())
    z = gt[:, None]
    boundary = (F.max_pool2d(z, 11, 1, 5) + F.max_pool2d(-z, 11, 1, 5))[:, 0] > 0
    error = (pred - gt).abs()

    def plane_mean(depth):
        keep = (gt == depth) & ~boundary
        return (pred * keep).sum((1, 2)) / keep.sum((1, 2))

    return dict(mae_m=stats['mae_m'], boundary_mae_m=error[boundary].mean().item(),
                plane_mae_m=error[~boundary].mean().item(),
                plateau_step_m=(plane_mean(5.) - plane_mean(2.)).mean().item(),
                **{k: stats['detail'][k] for k in ('jump_gradient_mae_m', 'other_gradient_mae_m',
                                                    'jump_abs_gradient_ratio')})


def run(arch, seed, training, validation):
    cfg = dict(SETTINGS, device='cpu', amp=False, depth_backend='da', encoder='vits',
               da_model_type='metric', metric_max_depth=20., attention_backend='sdpa',
               checkpoint=None, checkpoint_da_activations=False, training_input='raw',
               expected_hw=None, center_crop_hw=None, resize_before_inference_crop=False,
               depth_min=.6, depth_max=9., train_depth_policy='ignore', psf_texture_weight=0.,
               spatial_mode='phase', phase_arch=arch, phase_grid_xy=GRID_XY, phase_mask_mode='fixed',
               phase_mask_seed=41, batch_size=GRID_XY[0]*GRID_XY[1], use_coordinate_prior=True,
               phase_refine_rows=0, phase_feature_channels=4, phase_fusion_width=24,
               phase_use_corr=True, psf_corr_lags=[2, 3, 5, 7], psf_noise_floor=.01, phase_aux_weight=0.,
               use_refiner=False, use_global_depth=False, freeze_encoder=True, freeze_da=False,
               lr_decoder=LR_DECODER, lr_extra=1e-5, lr_phase_fusion=LR_FUSION,
               depth_l1_weight=1., depth_edge_weight=.1)
    validate_spatial(cfg, training=True)
    torch.manual_seed(seed)
    net = DepthModel(cfg, load_pretrained=False)
    opt = optimizer_for(net, cfg)
    rates = [group['lr'] for group in opt.param_groups]
    if arch == 'fusion' and LR_FUSION not in rates:
        raise RuntimeError('Missing phase fusion parameter group. Check model.py and train.py versions.')
    print(f'{arch} CPU FP32 untrained ViT-S seed={seed} grid={GRID_XY} '
          f'updates={STEPS} lr={rates}', flush=True)
    y, gt = training
    for step in range(STEPS + 1):
        if step in (0, STEPS//2, STEPS):
            result = evaluate(net, cfg, validation)
            print(f'  step={step} ' + ' '.join(f'{k}={v:.4f}' for k, v in result.items()), flush=True)
        if step == STEPS:
            return result
        net.train()
        opt.zero_grad(set_to_none=True)
        depth = net.forward_frame(y[step], chunk=cfg['batch_size'])
        target = gt[step:step+1]
        loss_terms(depth[None], target, target > 0, cfg)['loss'].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()


def main():
    torch.set_num_threads(2)
    results = {key: [] for key in ARCHITECTURES}
    with TemporaryDirectory() as tmp, patch.object(sampling, 'MASK_DIR', Path(tmp)):
        for seed in SEEDS:
            training = samples(STEPS, seed)
            validation = samples(VALID_FRAMES, seed + 10000, balanced=True)
            print(f'seed={seed} constant_mae_m=1.5000 '
                  f'known_doublet_accuracy={check_signal(validation):.4f}', flush=True)
            for key in ARCHITECTURES:
                results[key].append(run(key, seed, training, validation))
    for key, rows in results.items():
        means = {k: sum(row[k] for row in rows)/len(rows) for k in rows[0]}
        print(f'{key} mean ({len(rows)} seeds) ' + ' '.join(f'{k}={v:.4f}' for k, v in means.items()))


if __name__ == '__main__':
    main()
