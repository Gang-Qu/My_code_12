"""合成方向线索自检。只比较不同输入增益的学习情况，无法代替实拍标定和整图评估。"""
import torch
from torch.nn import functional as F

from metrics import loss_terms
from model import DepthModel
from settings import SETTINGS
from tile_training import overlap_loss
from train import optimizer_for


GAINS = (0, 4, 8)
SEED, STEPS, TEST_SCENES = 41, 360, 16
DEVICE = 'cpu'  # CPU FP32 reference. Set to 'cuda' to run on the GPU.
HW = (64, 136)
ORIGINS = [(0, 0), (0, 56)]


def pair(device, generator=None):
    # 2 m and 5 m correspond to horizontal and vertical doublets. Swap the
    # halves randomly so an absolute position cannot predict the label.
    x = torch.rand(HW, generator=generator)
    swap = torch.rand((), generator=generator) < .5
    far = ((torch.arange(HW[1]) >= HW[1] // 2) ^ swap).expand(HW)
    gt = 2 + 3 * far.float()
    horizontal = (x.roll(5, 1) + x.roll(-5, 1)) / 2
    vertical = (x.roll(5, 0) + x.roll(-5, 0)) / 2
    y = F.avg_pool2d(torch.where(far, vertical, horizontal)[None, None], 3, 1, 1)[0, 0]
    return tuple(torch.stack([a[:, s:s+80] for _, s in ORIGINS]).to(device) for a in (y, gt))


def run(gain):
    torch.manual_seed(SEED)
    c = dict(SETTINGS, device=DEVICE, depth_backend='psf_lite', checkpoint=None,
             psf_lite_width=16, lr_psf_lite=3e-4, psf_lite_contrast_gain=gain,
             spatial_mode='tiles', phase_mask_mode='fixed', use_coordinate_prior=True,
             freeze_encoder=False, freeze_psf_lite=False, use_refiner=False,
             depth_l1_weight=1., depth_edge_weight=.1, overlap_loss_weight=.05)
    model = DepthModel(c).to(DEVICE).train()
    opt = optimizer_for(model, c)
    mae = []
    for _ in range(STEPS):
        y, gt = pair(DEVICE)
        valid = torch.ones_like(gt, dtype=torch.bool)
        opt.zero_grad(set_to_none=True)
        pred = model.forward_tiles(y, ORIGINS, HW)
        terms = loss_terms(pred, gt, valid, c)
        mae.append(terms['depth_l1'].detach())
        loss = terms['loss'] + c['overlap_loss_weight'] * overlap_loss(pred, valid, ORIGINS)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    model.eval()
    held_out = torch.Generator().manual_seed(SEED + 1)
    with torch.no_grad():
        y, gt = zip(*(pair(DEVICE, held_out) for _ in range(TEST_SCENES)))
        pred = model.forward_tiles(torch.cat(y), ORIGINS * TEST_SCENES, HW)
        error = (pred - torch.cat(gt)).abs().mean()
        spread = pred.flatten(1).std(dim=1).mean()
    print(f'gain={gain} train_last60_MAE_m={torch.stack(mae[-60:]).mean():.4f} '
          f'heldout_tile_MAE_m={error:.4f} mean_within_tile_std_m={spread:.4f}', flush=True)


if __name__ == '__main__':
    if DEVICE == 'cpu':
        torch.set_num_threads(2)
    print(f'FP32 {DEVICE}, {STEPS} updates, {TEST_SCENES} held-out scenes. Constant 3 m MAE = 1.5 m.')
    for value in GAINS:
        run(value)
