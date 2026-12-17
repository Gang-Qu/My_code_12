"""Optional epoch-level LR decay on a pooled validation metric."""
import math
from numbers import Real

from torch.optim.lr_scheduler import ReduceLROnPlateau


_DIRECTIONS = {'mae_m': 'min', 'loss': 'min', 'accuracy_3pct': 'max', 'delta1': 'max'}


def _rates(opt):
    return [float(group['lr']) for group in opt.param_groups]


def make_scheduler(opt, c):
    name = c.get('lr_scheduler', 'none')
    if name == 'none':
        return None
    if name != 'plateau':
        raise ValueError(f"lr_scheduler={name!r} must be 'none' or 'plateau'")
    metric = c.get('plateau_metric', 'mae_m')
    if not isinstance(metric, str) or metric not in _DIRECTIONS:
        raise ValueError(f'plateau_metric={metric!r} must be one of {list(_DIRECTIONS)}')
    patience = c.get('plateau_patience', 5)
    if type(patience) is not int or patience < 0:
        raise ValueError(f'plateau_patience={patience!r} must be a nonnegative integer')
    factor = c.get('plateau_factor', .5)
    threshold = c.get('plateau_threshold', .001)
    ratio = c.get('plateau_min_ratio', .05)
    for key, value in (('plateau_factor', factor), ('plateau_threshold', threshold),
                       ('plateau_min_ratio', ratio)):
        if (isinstance(value, bool) or not isinstance(value, Real) or
                not 0 <= value < 1 or (key == 'plateau_factor' and value == 0)):
            bounds = '(0,1)' if key == 'plateau_factor' else '[0,1)'
            raise ValueError(f'{key}={value!r} must be in {bounds}')
    # A shared absolute floor or epsilon would change the encoder/decoder LR
    # ratio when the slowest group approaches the default torch epsilon.
    return ReduceLROnPlateau(opt, mode=_DIRECTIONS[metric], patience=patience,
                             factor=float(factor), threshold=float(threshold),
                             threshold_mode='rel', eps=0.,
                             min_lr=[lr * float(ratio) for lr in _rates(opt)])


def update_scheduler(scheduler, opt, c, validation):
    """Call once after validation. Missing measurements do not consume patience."""
    before = _rates(opt)
    metric = c.get('plateau_metric', 'mae_m') if scheduler is not None else None
    value = None
    reason = None
    if scheduler is None:
        reason = 'disabled'
    elif not validation or validation.get('valid_pixels', 1) == 0:
        reason = 'empty_validation'
    else:
        raw = validation.get(metric)
        if raw is None:
            reason = 'missing_metric'
        elif not math.isfinite(float(raw)):
            reason = 'nonfinite_metric'
        else:
            value = float(raw)
            scheduler.step(value)
    after = _rates(opt)
    return dict(lr_scheduler='plateau' if scheduler is not None else 'none',
                metric=metric, metric_value=value, lr_before=before, lr_after=after,
                reduced=any(b > a for b, a in zip(before, after)), skip_reason=reason)
