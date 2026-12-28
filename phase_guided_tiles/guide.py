"""Estimate only per-frame bias parameters, never network weights.

A tile owns K corrections in metres, indexed by a *relative* phase coordinate.
Linear interpolation of adjacent coefficients permits distinct offsets on the
two sides of a boundary. Fit them jointly on a common sensor sampling lattice.
"""
import cv2
import numpy as np
from scipy import sparse
from scipy.optimize import minimize


def relative_phase(phase, valid, blur):
    """No Phase depth in metres enters the estimate. Suppress periodic fine grain."""
    if not np.isfinite(phase).all() or not valid.any():
        raise ValueError('Phase must be finite and the measurement must have usable pixels')
    # A regular 2-D stride can lock onto just one phase of a periodic mask.
    if phase.size > 500000:
        ids = np.random.default_rng(41).integers(phase.size, size=500000)
        v = phase.ravel()[ids[valid.ravel()[ids]]]
    else:
        v = phase[valid]
    if not len(v):
        v = phase[valid]
    a,b = np.percentile(v, [5,95])
    if b-a <= 1e-6*max(abs(a),abs(b),1e-6):
        a,b = np.percentile(v,[.5,99.5])
    if b-a <= 1e-6*max(abs(a),abs(b),1e-6):
        return None
    guide = np.clip((phase-np.float32(a))/np.float32(b-a),0.,1.)
    if blur > 1:
        # Masked local mean: bad camera samples must not create guide edges.
        f = valid.astype(np.float32)
        guide *= f
        guide = cv2.blur(guide, (blur,blur))
        guide /= np.maximum(cv2.blur(f, (blur,blur)), 1e-6)
    return np.clip(guide, 0., 1., out=guide)


def sample_patch(depth, top, left, step):
    """Thin on the common ROI lattice, not at independent per-tile offsets."""
    u, v = (-top)%step, (-left)%step
    return ((top+u)//step, (left+v)//step, depth[u::step,v::step].clone().contiguous())


def _basis(guide, k):
    pos = guide*(k-1)
    ix = np.minimum(pos.astype(np.int32),k-2)
    return ix, pos-ix.astype(pos.dtype)


def _system(plan, samples, wy, wx, step, r, stable, k):
    """Rows of rendered describe the EXACT cosine-blended bias at sampled pixels."""
    rows,cols = plan['grid_hw']
    ys,xs = plan['starts_y'],plan['starts_x']
    n = rows*cols
    h,w = r.shape
    indices = np.arange(h*w, dtype=np.int32).reshape(h,w)
    idx, t = _basis(r, k)
    records, targets = [], []
    for i,(top,left,d) in enumerate(samples):
        a,b = divmod(i,cols)
        end_y,end_x = top+d.shape[0],left+d.shape[1]
        sl = np.s_[top:end_y,left:end_x]
        weight = wy[a][(-ys[a])%step::step,None] * wx[b][None,(-xs[b])%step::step]
        records.append((indices[sl].ravel(), (i*k+idx[sl]).ravel(), t[sl].ravel(), weight.ravel()))
        for j in ([i-cols] if a else []) + ([i-1] if b else []):
            py,px,prev = samples[j]
            sy,sx = max(top,py),max(left,px)
            ey,ex = min(end_y,py+prev.shape[0]),min(end_x,px+prev.shape[1])
            if ey <= sy or ex <= sx:
                continue
            region = np.s_[sy:ey,sx:ex]
            delta = (prev[sy-py:ey-py,sx-px:ex-px] - d[sy-top:ey-top,sx-left:ex-left])
            q = stable[region].ravel()
            keep = q > 1.e-4
            if keep.any():
                targets.append(((i*k+idx[region]).ravel()[keep], (j*k+idx[region]).ravel()[keep],
                                t[region].ravel()[keep], delta.ravel()[keep], q[keep]))
    if not targets:
        return None
    first,second,f,target,confidence = [np.concatenate(v) for v in zip(*targets)]
    rr = np.arange(len(f), dtype=np.int32)
    design = sparse.csr_matrix((np.concatenate((1-f,f,f-1,-f)),
                               (np.tile(rr,4), np.concatenate((first,first+1,second,second+1)))),
                               shape=(len(rr), n*k),dtype=np.float64)
    pi,ci,f,scale = [np.concatenate(v) for v in zip(*records)]
    rendered = sparse.csr_matrix((np.concatenate((scale*(1-f),scale*f)),
                                  (np.tile(pi,2),np.concatenate((ci,ci+1)))),
                                 shape=(h*w,n*k),dtype=np.float64)
    rendered.eliminate_zeros()
    return design,target.astype(float),confidence.astype(float),rendered


def _ordering(r, stable, initial, rendered, c):
    """Compare stable points on opposite sides of a sustained Phase change."""
    ids = np.arange(r.size).reshape(r.shape)
    sides = []
    gap = max(1,round(c['order_span_px']/c['fit_step_px']))
    for axis in (0,1):
        left = ids.swapaxes(0,axis)[:-gap].ravel()
        right = ids.swapaxes(0,axis)[gap:].ravel()
        dr = r.ravel()[right] - r.ravel()[left]
        if not c['phase_far_is_larger']:
            dr = -dr
        good = ((np.abs(dr) >= c['order_min_phase']) & (stable.ravel()[left] >= .5)
                & (stable.ravel()[right] >= .5))
        sides.append((np.where(dr>0, left, right)[good], np.where(dr>0, right, left)[good]))
    near,far = [np.concatenate(v) for v in zip(*sides)]
    return rendered[far]-rendered[near], initial.ravel()[far].astype(float)-initial.ravel()[near]


def _fit(design, delta, weight, order, c, start=None):
    """Convex Huber overlap residual + ridge + optional one-sided ordinal cost."""
    count = design.shape[1]
    k = c['phase_knots']
    cap = c['tile_bias_limit_m']
    radius = c['huber_m']
    dt = design.T.tocsr()
    w = weight / max(weight.sum(), 1.)
    ridge = c['anchor_weight']/count
    smooth = c['knot_smooth_weight']/count
    # Many knots have little or no overlap support. Diagonal rescaling of the
    # variables speeds the bounded solve without changing its objective or box.
    degree = np.full(count, 2.)
    degree[::k] = degree[k-1::k] = 1.
    diag = dt.power(2) @ w + ridge + smooth*degree
    if order is not None:
        matrix,baseline = order
        transpose = matrix.T.tocsr()
        # Prevent a handful of misdetected edges from controlling an entire ROI.
        ow = c['order_weight']/max(len(baseline), .01*len(weight), 1)
        diag += ow*np.asarray(transpose.power(2).sum(axis=1)).ravel()
    scale = np.sqrt(diag.mean()/diag)

    def objective(x):
        b = x*scale
        e = design @ b - delta
        psi = np.clip(e,-radius,radius)
        loss = (w*psi*(e-.5*psi)).sum()
        grad = dt @ (w*psi)
        if order is not None:
            e = np.minimum(matrix @ b + baseline,0.)
            psi = np.maximum(e,-radius)
            loss += ow*(psi*(e-.5*psi)).sum()
            grad += ow*(transpose @ psi)
        diff = np.diff(b.reshape(-1,k),axis=1)
        loss += .5*(ridge*(b*b).sum() + smooth*(diff*diff).sum())
        grad += ridge*b
        g = grad.reshape(-1,k)
        g[:,:-1] -= smooth*diff
        g[:,1:] += smooth*diff
        return loss,grad*scale

    result = minimize(objective, np.zeros(count) if start is None else start/scale, jac=True,
                      method='L-BFGS-B',bounds=list(zip(-cap/scale,cap/scale)),
                      options=dict(maxiter=c['solver_maxiter'],ftol=1e-12,gtol=1e-9))
    if not np.isfinite(result.x).all() or (not result.success and result.status != 1):
        raise RuntimeError(f'Phase bias solve failed: {result.message}')
    b = result.x*scale
    return b,dict(converged=bool(result.success), iterations=int(result.nit), message=str(result.message),
                  max_abs_bias_m=float(np.abs(b).max()),
                  sampled_overlap_mae_m=float(np.mean(np.abs(design @ b-delta))))


def _render(guide, initial, coeffs, plan, wy, wx, valid):
    """Evaluate the solved biases on native pixels with the original blend weights."""
    z = initial.copy()
    h,w = plan['tile_hw']
    k = coeffs.shape[1]
    for i,top in enumerate(plan['starts_y']):
        for j,left in enumerate(plan['starts_x']):
            sl = np.s_[top:top+h,left:left+w]
            lo,t = _basis(guide[sl],k)
            b = coeffs[i*len(wx)+j]
            value = b[lo]*(1-t)+b[lo+1]*t
            z[sl] += value * wy[i][:,None] * wx[j][None,:]
    # Keep the original depth on unusable measurements. Allow predictions outside the GT range.
    np.maximum(z,0,out=z,where=initial>=0)
    z[~valid] = initial[~valid]
    return z


def phase_fusion(initial, overlap, phase, measured, samples, plan, wy, wx, c):
    """D and E use only inference signals. The function has no depth-label argument."""
    guide = relative_phase(phase, measured, c['phase_blur_px'])
    if guide is None or len(samples) <= 1:
        return overlap, overlap, dict(fallback='C: no Phase contrast or only one window')
    step = c['fit_step_px']
    k = c['phase_knots']
    r = guide[::step,::step]
    # Estimate local edge strength on the fitting grid, without wrapping borders.
    kernel = np.ones((3,3),np.uint8)
    spread = cv2.dilate(r,kernel) - cv2.erode(r,kernel)
    stable = measured[::step,::step]*np.exp(-.5*(spread/c['edge_sigma'])**2)
    system = _system(plan,samples,wy,wx,step,r,stable,k)
    if system is None:
        return overlap,overlap,dict(fallback='C: no usable overlap samples')
    matrix,target,weight,rendered = system
    order = _ordering(r,stable,initial[::step,::step],rendered,c)
    d,report_d = _fit(matrix,target,weight,None,c)
    scores = order[0]@d + order[1]
    if c['order_weight'] and (scores < 0).any():
        e,report_e = _fit(matrix,target,weight,order,c,d)
    else:
        reason = ('order_weight=0' if not c['order_weight'] else
                  'no stable pairs' if not len(scores) else 'no order reversal')
        e,report_e = d, dict(report_d, reused_D=True, reason=reason)
    def diagnostics(b, report):
        values = order[0]@b+order[1]
        report['reversed_fraction'] = float(np.mean(values<0)) if len(values) else None
        report['mean_reversal_m'] = float(np.maximum(-values,0).mean()) if len(values) else None
        report['offsets_m'] = b.reshape(-1,k).tolist()
    diagnostics(d,report_d)
    diagnostics(e,report_e)
    result_d = _render(guide,initial,d.reshape(-1,k),plan,wy,wx,measured)
    result_e = result_d if e is d else _render(guide,initial,e.reshape(-1,k),plan,wy,wx,measured)
    return result_d,result_e,dict(overlap_samples=len(target), order_pairs=len(scores),
            sampled_raw_overlap_mae_m=float(np.abs(target).mean()), D=report_d,E=report_e)
