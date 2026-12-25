"""Frozen-model, paired PSF interventions. All distances are in metres."""
import math
import numpy as np


_STRIP_PIXELS = 64 * 1024
_COUNTS = ('valid_pixels', 'nonfinite_pixels', 'changed_pixels', '_correct', '_ties')
_SUMS = ('_err_a', '_err_b_original', '_err_b_code', '_abs_shift', '_abs_change',
         '_delta_error', '_cross', '_energy', '_centered_cross', '_centered_energy')


def _empty():
    return {**dict.fromkeys(_COUNTS, 0), **dict.fromkeys(_SUMS, 0.)}


def _report(t, protocol):
    coded, minimum, tie = protocol
    n, k = t['valid_pixels'], t['changed_pixels']
    return dict(
        **t, _coded=coded, _min_change_m=minimum, _tie_m=tie,
        mae_a_m=t['_err_a']/n if n else None,
        mae_b_to_original_m=t['_err_b_original']/n if n else None,
        mae_b_to_code_m=t['_err_b_code']/n if n and coded else None,
        mean_abs_shift_m=t['_abs_shift']/n if n else None,
        mean_abs_code_change_m=t['_abs_change']/k if k else None,
        beta=t['_cross']/t['_energy'] if t['_energy'] else None,
        centered_beta=t['_centered_cross']/t['_centered_energy'] if t['_centered_energy'] else None,
        direction_accuracy=t['_correct']/k if k else None,
        unchanged_fraction=t['_ties']/k if k else None,
        opposite_fraction=(k-t['_correct']-t['_ties'])/k if k else None,
        delta_mae_m=t['_delta_error']/k if k else None,
    )


def measure(pred_a, pred_b, code_a, code_b, valid, *, min_change_m=0.1, tie_m=0.01):
    """Compare A (original) and B (intervention) at the same sensor coordinates.

    MAEs and mean_abs_shift_m use all finite, valid pairs. Beta, direction,
    unchanged/opposite fractions and delta_mae_m use nonzero code changes at
    least min_change_m. Predictions moving by at most tie_m count as ties,
    never as correct directions. A clear input has code_b=None, not depth 0.
    Keep underscore-prefixed totals until after aggregate().
    """
    minimum, tie = float(min_change_m), float(tie_m)
    if not all(math.isfinite(x) and x >= 0 for x in (minimum, tie)):
        raise ValueError('min_change_m and tie_m must be finite and nonnegative')
    mask = np.asarray(valid)
    if mask.ndim != 2 or mask.dtype.kind not in 'biu':
        raise ValueError('valid must be a boolean or integer HxW mask')
    values = dict(pred_a=pred_a, pred_b=pred_b, code_a=code_a)
    if code_b is not None:
        values['code_b'] = code_b
    arrays = []
    for name, value in values.items():
        a = np.asarray(value)
        if a.shape != mask.shape or a.dtype.kind not in 'iuf':
            raise ValueError(f'{name} must be a real numeric array of shape {mask.shape}, got {a.shape} {a.dtype}')
        arrays.append(a)
    t = _empty()
    sum_d = sum_r = 0.
    rows = max(1, _STRIP_PIXELS // max(1, mask.shape[1]))
    for start in range(0, len(mask), rows):
        strip = slice(start, start+rows)
        ok = mask[strip] != 0
        requested = int(ok.sum())
        if not requested:
            continue
        for a in arrays:
            ok &= np.isfinite(a[strip])
        p, q, z, *other = [a[strip][ok].astype(np.float64, copy=False) for a in arrays]
        t['valid_pixels'] += p.size
        t['nonfinite_pixels'] += requested - p.size
        t['_err_a'] += float(np.abs(p-z).sum())
        t['_err_b_original'] += float(np.abs(q-z).sum())
        shift = q-p
        t['_abs_shift'] += float(np.abs(shift).sum())
        if not other:
            continue
        w = other[0]
        t['_err_b_code'] += float(np.abs(q-w).sum())
        # Compare threshold endpoints at input precision, e.g. 3.1f - 3f < 0.1.
        # Symmetric endpoints give identical masks if the pair is reversed.
        code_dtype = np.result_type(arrays[2].dtype, arrays[3].dtype, np.float32)
        pred_dtype = np.result_type(arrays[0].dtype, arrays[1].dtype, np.float32)
        threshold = (np.minimum(z, w) + minimum).astype(code_dtype, copy=False)
        changed = (z != w) & (np.maximum(z, w) >= threshold)
        tied = np.maximum(p, q) <= (np.minimum(p, q) + tie).astype(pred_dtype, copy=False)
        d = (w-z)[changed]
        r = shift[changed]
        product = d*r
        sum_d += float(d.sum())
        sum_r += float(r.sum())
        ties = tied[changed]
        t['changed_pixels'] += d.size
        t['_correct'] += int(np.count_nonzero((product > 0) & ~ties))
        t['_ties'] += int(np.count_nonzero(ties))
        t['_abs_change'] += float(np.abs(d).sum())
        t['_delta_error'] += float(np.abs(r-d).sum())
        t['_cross'] += float(product.sum())
        t['_energy'] += float((d*d).sum())
    # Remove a common depth drift separately in each A/B pair before pooling.
    k = t['changed_pixels']
    if k:
        energy = t['_energy'] - sum_d**2/k
        if energy > 1.e-12 * t['_energy']:
            t['_centered_energy'] = energy
            t['_centered_cross'] = t['_cross'] - sum_d*sum_r/k
    return _report(t, (code_b is not None, minimum, tie))


def aggregate(rows):
    """Pool raw pixel totals, including sum(d*r)/sum(d*d), not mean image beta."""
    totals = _empty()
    protocol = None
    for row in rows:
        current = (row['_coded'], row['_min_change_m'], row['_tie_m'])
        if protocol is not None and current != protocol:
            raise ValueError('Group coded and uncoded cases and different thresholds separately')
        protocol = current
        for key in totals:
            totals[key] += row[key]
    return _report(totals, protocol or (None, None, None))
