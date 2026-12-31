"""Training-only selection and differentiable merging of native DPT windows."""
from random import Random

import torch

from tile_inference import _axis_weights


def select_windows(valid, layout, count, seed, epoch, frame_index):
    """Return sorted row-major IDs. The same epoch/frame gives the same selection on resume."""
    if type(count) is not int or count < 1:
        raise ValueError(f'train_decode_windows must be a positive integer, got {count!r}')
    ys, xs = layout['starts_y'], layout['starts_x']
    h, w = layout['tile_hw']
    nx = len(xs)
    # Slices of the host mask exclude padding and invalid / non-supervised pixels.
    eligible = [i * nx + j for i, y in enumerate(ys) for j, x in enumerate(xs)
                if valid[14*y:14*(y+h), 14*x:14*(x+w)].any()]
    if not eligible:
        raise ValueError('No decoder window has a valid depth pixel')
    if count >= len(eligible):
        return tuple(eligible)
    rng = Random(f'{seed}/{epoch}/{frame_index}')
    chosen = rng.sample(eligible, count)
    if count >= 2:
        # Keep a physical neighbor pair when possible. Do not wrap the last column into the next row.
        pool = set(eligible)
        picked = set(chosen)
        pairs = [(i, j) for i in eligible for j in
                 ((i+nx, i+1) if i % nx + 1 < nx else (i+nx,)) if j in pool]
        if pairs and not any(i in picked and j in picked for i, j in pairs):
            a, b = rng.choice(pairs)
            chosen = [a, b] + [i for i in chosen if i not in (a, b)][:count-2]
    return tuple(sorted(chosen))


def blend_selected(windows, layout, window_ids, indices, hw):
    """Fuse only selected physical windows. No loss on unobserved pixels.

    Each scatter row is a whole 14x14 patch. The int64 indices are therefore 196x
    smaller than a full list of output pixel addresses. Use FP32 even under autocast.
    """
    device = windows.device
    windows = windows.float()
    n, h, w = windows.shape
    th, tw = layout['padded_hw']
    ys = [y*14 for y in layout['starts_y']]
    xs = [x*14 for x in layout['starts_x']]
    wy = _axis_weights(ys, h, device)
    wx = _axis_weights(xs, w, device)
    yidx, xidx = zip(*(divmod(i, len(xs)) for i in window_ids))
    alpha = torch.stack([wy[i] for i in yidx])[:, :, None] * torch.stack([wx[j] for j in xidx])[:, None, :]
    addr = indices.reshape(-1)

    def scatter(a):
        patches = a.reshape(n, h//14, 14, w//14, 14).transpose(2, 3).reshape(-1, 196)
        out = a.new_zeros(th*tw, 196).index_add_(0, addr, patches)
        return out.reshape(th, tw, 14, 14).transpose(1, 2).reshape(th*14, tw*14)[:hw[0], :hw[1]]

    denom = scatter(alpha)
    covered = denom > 0
    # Very small positive weights near a corner must survive (sometimes < 1e-9).
    denom.masked_fill_(~covered, 1.)
    return scatter(windows * alpha) / denom, covered
