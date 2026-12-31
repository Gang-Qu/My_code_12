"""Inspect the first native measurement of each split. No network and no labels."""
import json

import numpy as np
from PIL import Image, ImageDraw
import torch

from .geometry import BlockPhase
from .reconstruction import decode_plan


def _preview(y, sub, plan, path):
    sample = y[::4, ::4]
    lo, hi = np.percentile(sample, (1., 99.5))
    if hi <= lo:
        lo, hi = float(y.min()), float(y.max())
    def draw(a, limit):
        img = Image.fromarray(((a-lo)*(255/max(hi-lo, 1.e-10))).clip(0,255).astype('uint8'))
        img.thumbnail(limit)
        return img.convert('RGB')
    src, part = draw(y, (1024,760)), draw(sub, (760,760))
    h, w = plan.hw
    bh, bw = plan.block_hw
    pen = ImageDraw.Draw(src)
    for i in plan.y_blocks[0]:
        for j in plan.x_blocks[0]:
            row, col = i * bh, j * bw
            if row >= h or col >= w:
                continue
            left, top = int(col*src.width/w), int(row*src.height/h)
            right = min(src.width-1, max(left, int((col+bw)*src.width/w)-1))
            bottom = min(src.height-1, max(top, int((row+bh)*src.height/h)-1))
            pen.rectangle((left, top, right, bottom), outline=(73,255,160))
    src_width = max(340, src.width)
    canvas = Image.new('RGB', (src_width+max(200, part.width)+36, max(src.height,part.height)+46), (23,27,36))
    canvas.paste(src, (12,34))
    canvas.paste(part, (src_width+24,34))
    pen = ImageDraw.Draw(canvas)
    method = 'grouped' if plan.grouped else 'regular'
    pen.text((12,9), f'Sensor ROI | phase 0 | {bh} x {bw} blocks | {method}', fill='white')
    pen.text((src_width+24,9), f'Packed | {plan.part_hw[0]} x {plan.part_hw[1]}', fill='white')
    canvas.save(path)


def audit(frame, c, folder):
    folder.mkdir(parents=True, exist_ok=True)
    src = torch.as_tensor(frame['y'], dtype=torch.float32)
    plan = BlockPhase(src.shape, c['block_hw'], c['grid_xy'], grouped=c.get('grouped_sampling', False))
    parts = plan.gather(src, range(plan.count))
    if not torch.equal(plan.restore(parts), src):
        raise RuntimeError('Pixel round-trip failed. Check invalid measurements and phase mapping.')
    th, tw = plan.token_hw
    ids = plan.token_indices(plan.active, 'cpu').flatten()
    counts = torch.bincount(ids[ids >= 0], minlength=th*tw)
    if counts.numel()!=th*tw or not (counts==1).all():
        raise RuntimeError('DA tokens must have a unique physical destination')
    details = dict(plan.summary(), source=frame['name'], origin_yx=frame['origin_yx'],
                   sensor_hw=frame['sensor_hw'], pixel_roundtrip_exact=True, unique_tokens=th*tw,
                   valid_image_pixels=src.numel(), virtual_pixels=parts.numel()-src.numel(),
                   stage2_layout_tokens=decode_plan(plan.token_hw,c))
    (folder/'sampling.json').write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding='utf-8')
    _preview(src.numpy(), parts[0].numpy(), plan, folder/'sampling.png')
    print(f"[sampling] {folder.name} grouped={plan.grouped}: {plan.hw} -> {len(plan.active)}/{plan.count} x {plan.part_hw}"
          f" -> {plan.hw}, exact. {th} x {tw} physical tokens.", flush=True)
