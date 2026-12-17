from decimal import Decimal
import numpy as np
import torch

DEPTH_BIN_WIDTH_M = Decimal('0.1')
RELATIVE_ERROR_LIMIT = .03
DELTA_BASE = 1.25
STATS_STRIP_PIXELS = 512 * 1024
JUMP_M = .1


def depth_bin_edges(minimum, maximum):
    lo, hi = Decimal(str(minimum)), Decimal(str(maximum))
    bins = int(((hi - lo) / DEPTH_BIN_WIDTH_M).to_integral_value(rounding='ROUND_CEILING'))
    return np.array([float(lo + i * DEPTH_BIN_WIDTH_M) for i in range(bins)] + [float(hi)])


def _depth_statistics(pred, gt, valid, edges=None):
    p = pred[valid].astype(np.float64)
    g = gt[valid].astype(np.float64)
    if not np.isfinite(p).all():
        raise FloatingPointError('Nonfinite prediction at valid depth pixels')
    if not (np.isfinite(g) & (g > 0)).all():
        raise ValueError('Depth metrics require finite positive GT at valid=True pixels')

    e = np.abs(p - g)
    ratio = np.full_like(g, np.inf)
    positive = p > 0
    ratio[positive] = np.maximum(p[positive] / g[positive], g[positive] / p[positive])
    # Each column is reduced before the next pixel-sized temporary is created.
    def columns():
        yield e
        yield e / g
        yield e * e
        for k in (1, 2, 3):
            yield ratio < DELTA_BASE**k
        yield e / g <= RELATIVE_ERROR_LIMIT

    if edges is None:
        return np.array([len(g), *(v.sum() for v in columns())], dtype=np.float64), None

    # Compare edges at the precision in which the input depth was stored, so
    # e.g. float32(0.7) is assigned to the bin starting at 0.7.
    boundaries = edges.astype(gt.dtype) if np.issubdtype(gt.dtype, np.floating) else edges
    n_bins = len(edges) - 1
    ids = np.searchsorted(boundaries[1:-1], g, side='right')
    ids[(g < boundaries[0]) | (g > boundaries[-1])] = n_bins
    grouped = np.empty((n_bins + 1, 8), dtype=np.float64)
    grouped[:, 0] = np.bincount(ids, minlength=n_bins + 1)
    for j, values in enumerate(columns(), 1):
        grouped[:, j] = np.bincount(ids, weights=values, minlength=n_bins + 1)
    return grouped.sum(axis=0), grouped[:n_bins]


def scores(s):
    n = s[0]
    names = ['mae_m', 'abs_rel', 'rmse_m', 'delta1', 'delta2', 'delta3', 'accuracy_3pct']
    values = dict.fromkeys(names, None) if not n else dict(zip(
        names, [s[1]/n, s[2]/n, (s[3]/n)**.5, *list(s[4:]/n)]))
    return dict(valid_pixels=int(n), within_3pct_pixels=int(s[7]), **values)


def loss_terms(pred, gt, valid, c):
    """L1 metres plus supervised finite differences on the supplied pixel grid.

    Mask before subtraction so NaN/Inf in invalid GT cannot enter autograd.
    Edge loss compares gradients; it is not total-variation smoothing.
    """
    if pred.shape != gt.shape or gt.shape != valid.shape or pred.ndim != 3:
        raise ValueError(f'loss要求相同[B,H,W]：pred={pred.shape}, gt={gt.shape}, valid={valid.shape}')
    if valid.dtype != torch.bool:
        raise ValueError(f'loss valid.dtype={valid.dtype}，要求torch.bool')
    if not torch.isfinite(pred).all():
        raise FloatingPointError('Nonfinite depth prediction')
    count = valid.sum()
    if count.item() == 0:
        raise ValueError('当前batch没有有效深度像素；检查预处理有效掩码与深度范围')
    if not ((~valid) | (torch.isfinite(gt) & (gt > 0))).all():
        raise ValueError('loss: valid=True的真值必须是有限正米制深度')
    residual = torch.where(valid, pred, 0.) - torch.where(valid, gt, 0.)
    l1 = residual.abs().sum() / count
    horizontal = valid[..., :, 1:] & valid[..., :, :-1]
    vertical = valid[..., 1:, :] & valid[..., :-1, :]
    edge_sum = ((residual[..., :, 1:] - residual[..., :, :-1]).abs().masked_fill(~horizontal, 0).sum()
                + (residual[..., 1:, :] - residual[..., :-1, :]).abs().masked_fill(~vertical, 0).sum())
    pairs = horizontal.sum() + vertical.sum()
    edge = edge_sum / pairs.clamp_min(1)  # zero valid pairs -> zero loss, no epsilon
    result = dict(loss=c['depth_l1_weight'] * l1 + c['depth_edge_weight'] * edge,
                  depth_l1=l1, depth_edge=edge)
    return result


def make_amp(c, device):
    """Configure training AMP. Reconstruction precision is set separately."""
    enabled = bool(c['amp'] and device.type == 'cuda')
    dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[c['amp_dtype']]
    if enabled and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError('amp_dtype=bfloat16不受当前GPU支持，请使用float16或设置amp=False')
    use_scaler = enabled and dtype == torch.float16
    if hasattr(torch.amp, 'GradScaler'):
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    return enabled, dtype, scaler


def _edge_sums(residual, truth, valid, rows):
    # The next row, if present, belongs only to the last vertical pair.
    sums = np.zeros(6)
    for axis, view in ((-1, slice(0, rows)), (-2, slice(None))):
        m = valid[:, view, :]
        ok = (m[:, :, 1:] & m[:, :, :-1]) if axis == -1 else (m[:, 1:, :] & m[:, :-1, :])
        dr = np.diff(residual[:, view, :], axis=axis)
        dz = np.diff(truth[:, view, :], axis=axis)
        jumps = ok & (np.abs(dz) >= JUMP_M)
        sums += (np.count_nonzero(ok), np.abs(dr).sum(where=ok), np.count_nonzero(jumps),
                 np.abs(dr[jumps]).sum(), np.abs(dz[jumps]).sum(), np.abs(dr[jumps]+dz[jumps]).sum())
    return sums


def _detail(sums):
    n, err, jumps, jump_err, gt_amp, pred_amp = sums
    return dict(jump_threshold_m=JUMP_M, jump_pairs=int(jumps),
                jump_fraction=float(jumps/n) if n else None,
                jump_gradient_mae_m=float(jump_err/jumps) if jumps else None,
                jump_abs_gradient_ratio=float(pred_amp/gt_amp) if gt_amp else None,
                other_gradient_mae_m=float((err-jump_err)/(n-jumps)) if n > jumps else None)


class EpochStats:
    """Pool pixels/edges, never average per-batch percentages or per-image MAEs."""
    def __init__(self, c):
        self.c = c
        self.total = np.zeros(8)
        self.edges = depth_bin_edges(c['depth_min'], c['depth_max'])
        self.bins = np.zeros((len(self.edges) - 1, 8))
        self.edge_sums = np.zeros(6)
        self.signed_error = 0.

    def update(self, pred, gt, valid):
        if pred.shape != gt.shape or gt.shape != valid.shape or pred.ndim != 3:
            raise ValueError('EpochStats requires matching [B,H,W] arrays')
        batch, height, width = gt.shape
        step = max(1, STATS_STRIP_PIXELS // max(1, batch*width))
        ss, edge, signed = np.zeros(8), np.zeros(6), 0.
        for y in range(0, height, step):
            end = min(y+step, height)
            core = np.s_[:, y:end, :]
            values, bins = _depth_statistics(pred[core], gt[core], valid[core], self.edges)
            ss += values
            self.bins += bins
            extended = np.s_[:, y:end+1, :]
            m = valid[extended]
            truth = np.where(m, gt[extended], 0.).astype(np.float64)
            r = np.where(m, pred[extended], 0.).astype(np.float64) - truth
            signed += float(r[:, :end-y].sum())
            edge += _edge_sums(r, truth, m, end-y)
        self.total += ss
        self.signed_error += signed
        self.edge_sums += edge
        return dict(**scores(ss), bias_m=signed/ss[0] if ss[0] else None, detail=_detail(edge))

    def result(self):
        result = scores(self.total)
        l1 = result['mae_m']
        pairs, error = self.edge_sums[:2]
        edge = error / pairs if pairs else 0.
        result.update(depth_l1=l1, depth_edge=edge if l1 is not None else None,
                      edge_pairs=int(pairs), detail=_detail(self.edge_sums),
                      bias_m=self.signed_error/self.total[0] if self.total[0] else None,
                      loss=None if l1 is None else self.c['depth_l1_weight']*l1 + self.c['depth_edge_weight']*edge)
        result['depth_bins'] = [dict(lower_m=lo, upper_m=hi,
                                    upper_inclusive=(i == len(self.bins)-1),
                                    pixel_fraction=float(s[0]/self.total[0]) if self.total[0] else None,
                                    **scores(s))
                                for i, (lo, hi, s) in enumerate(zip(self.edges[:-1], self.edges[1:], self.bins))]
        return result
