"""Estimate monotone Phase -> metres maps using raw Tiles as sparse references.

Only _render produces calibrated depth maps. It cannot see the Tiles raster.
"""
import cv2
import numpy as np
from scipy.optimize import lsq_linear
from scipy.stats import rankdata


def validate(c):
    for k in ('fit_step_px', 'min_anchors', 'curve_knots', 'fit_rounds'):
        if type(c[k]) is not int or c[k] < 1:
            raise ValueError(f'{k} must be a positive integer')
    if not 3 <= c['curve_knots'] <= 32:
        raise ValueError('curve_knots must be in [3,32]')
    for k in ('overlap_sigma_m', 'edge_fraction', 'min_phase_span_m', 'huber_m',
              'curve_prior', 'local_prior', 'local_limit_m'):
        if not 0 < c[k] < np.inf:
            raise ValueError(f'{k} must be positive and finite')
    if not 0 <= c['min_rank_corr'] < 1:
        raise ValueError('min_rank_corr must be in [0,1)')
    grid = c['local_grid_hw']
    if not isinstance(grid,(list,tuple)) or len(grid)!=2 or any(type(n) is not int or not 2<=n<=12 for n in grid):
        raise ValueError('local_grid_hw must be [rows,columns], each between 2 and 12')
    if not 0 < c['gain_min'] < c['gain_max'] < np.inf:
        raise ValueError('Require 0 < gain_min < gain_max')


def _quantiles(x, w, qs):
    ids = np.argsort(x)
    mass = np.cumsum(w[ids])
    return x[ids[np.searchsorted(mass,np.asarray(qs)*mass[-1])]]


def _rank_corr(x, y, w):
    # Weighted correlation of tied ranks. The sign test rejects reversed order.
    a,b = rankdata(x),rankdata(y)
    a -= np.average(a,weights=w)
    b -= np.average(b,weights=w)
    den = np.sqrt(np.sum(w*a*a)*np.sum(w*b*b))
    return float(np.clip(np.sum(w*a*b)/den,-1,1)) if den else 0.


def _robust(residual, delta):
    return delta / np.maximum(np.abs(residual),delta)


def _affine(x,y,w,c):
    """Positive, bounded slope with an unconstrained metre intercept."""
    q = w
    for _ in range(c['fit_rounds']):
        mx,my = np.average(x,weights=q),np.average(y,weights=q)
        u = x-mx
        slope = np.sum(q*u*(y-my))/max(np.sum(q*u*u),1e-16)
        slope = float(np.clip(slope,c['gain_min'],c['gain_max']))
        offset = float(my-slope*mx)
        q = w*_robust(slope*x+offset-y,c['huber_m'])
    return slope,offset


def _curve(x,y,w,knots,prior,strength,c):
    """IRLS. Each small constrained solve uses only a tridiagonal data Gram matrix."""
    n = len(knots)
    h = knots[1]-knots[0]
    u = np.clip((x-knots[0])/h,0,n-1)
    i = np.minimum(u.astype(np.int32),n-2)
    b = u-i
    a = 1-b
    diff = np.diff(np.eye(n),axis=0)
    # Penalize departure from the simpler curve, including its slope changes.
    penalty = (strength/n)*(np.eye(n)+diff.T@diff)
    # Knot values = first value plus the cumulative positive increments.
    accum = np.tril(np.ones((n,n)))
    lower = np.r_[-np.inf,np.full(n-1,c['gain_min']*h)]
    upper = np.r_[ np.inf,np.full(n-1,c['gain_max']*h)]
    v = prior.copy()
    for _ in range(c['fit_rounds']):
        q = w*_robust(v[i]*a + v[i+1]*b-y,c['huber_m'])
        def bins(s):
            return np.bincount(i,weights=s,minlength=n-1)
        diagonal = np.r_[bins(q*a*a),0.] + np.r_[0.,bins(q*b*b)]
        off = bins(q*a*b)
        gram = np.diag(diagonal)+np.diag(off,1)+np.diag(off,-1)+penalty
        rhs = np.r_[bins(q*a*y),0.] + np.r_[0.,bins(q*b*y)] + penalty@prior
        root = np.linalg.cholesky(gram)
        result = lsq_linear(root.T@accum,np.linalg.solve(root,rhs),
                            bounds=(lower,upper),method='bvls',tol=1e-10)
        if not result.success:
            raise RuntimeError(f'Constrained Phase fit failed: {result.message}')
        nxt = accum@result.x
        if np.max(np.abs(nxt-v)) < 1e-6:
            return nxt
        v = nxt
    return v


def _local(x,y,w,fy,fx,knots,base,c):
    """Overlapping tent supports are independent of all Tiles boundaries."""
    rows,cols = c['local_grid_hw']
    fy,fx = fy*(rows-1),fx*(cols-1)
    curves = np.broadcast_to(base,(rows,cols,len(base))).copy()
    mass = np.zeros((rows,cols))
    cap = c['local_limit_m']
    ridge = c['local_prior']*w.sum()/(rows*cols)
    for r in range(rows):
        yy = np.maximum(1-np.abs(fy-r),0)
        for s in range(cols):
            q = w*yy*np.maximum(1-np.abs(fx-s),0)
            take = q>0
            mass[r,s] = q.sum()
            if mass[r,s] < c['min_anchors']:
                continue
            local = _curve(x[take],y[take],q[take],knots,base,ridge,c)
            # min/max with shifted copies of the monotone prior keep its slope bounds.
            curves[r,s] = np.clip(local,base-cap,base+cap)
    return curves,mass


def _render(phase,valid,gain,offset,knots,curve,grid):
    """Native Phase pixels only. No per-window or per-pixel Tiles values enter here."""
    h,w = phase.shape
    gh,gw,k = grid.shape
    lo,hi = np.float32(knots[0]),np.float32(knots[-1])
    curve,grid = curve.astype(np.float32),grid.astype(np.float32)
    linear = phase*gain+offset
    mono = np.empty_like(phase)
    spatial = np.empty_like(phase)
    # Interpolate in X for each grid row once, then in Y and Phase in strips.
    gx = np.linspace(0,gw-1,w,dtype=np.float32)
    ix = np.minimum(gx.astype(np.int32),gw-2)
    wx = (gx-ix).astype(np.float32)[:,None]
    coeff = grid[:,ix,:]*(1-wx)+grid[:,ix+1,:]*wx
    gy = np.linspace(0,gh-1,h,dtype=np.float32)
    col = np.arange(w)
    for row in range(0,h,128):
        sl = slice(row,row+128)
        p = phase[sl]
        core = np.clip(p,lo,hi)
        # Outside reliable support continue with C's slope, not a flat plateau.
        tail = gain*(p-core)
        pos = (core-lo)*((k-1)/(hi-lo))
        i = np.minimum(pos.astype(np.int32),k-2)
        t = pos-i.astype(np.float32)
        mono[sl] = (1-t)*curve[i]+t*curve[i+1]+tail
        iy = np.minimum(gy[sl].astype(np.int32),gh-2)[:,None]
        wy = gy[sl,None]-iy.astype(np.float32)
        def row_value(j):
            return (1-t)*coeff[j,col,i]+t*coeff[j,col,i+1]
        spatial[sl] = (1-wy)*row_value(iy)+wy*row_value(iy+1)+tail
    for z in (linear,mono,spatial):
        np.maximum(z,0,out=z)
        z[~valid] = phase[~valid]
    return linear,mono,spatial


def calibrate(phase,tiles,valid,confidence,c):
    """No labels accepted. Return A, B, C, D, E and JSON-compatible fit information."""
    validate(c)
    step = c['fit_step_px']
    if phase.ndim!=2 or phase.shape!=tiles.shape or valid.shape!=phase.shape:
        raise ValueError('Expected Phase, Tiles and measurement_valid on the same [H,W] grid')
    if not np.isfinite(phase).all() or not np.isfinite(tiles).all():
        raise ValueError('Phase and Tiles predictions must be finite')
    p = phase[::step,::step]
    t = tiles[::step,::step]
    if confidence.shape!=p.shape or not np.isfinite(confidence).all() or (confidence<0).any() or (confidence>1).any():
        raise ValueError('Invalid Tiles confidence shape or values, check fit_step_px')
    ok = valid[::step,::step] & (p>0) & (t>0) & (confidence>0)
    info = dict(candidate_anchors=int(ok.sum()), fit_step_px=step)
    def fallback(reason):
        info['fallback'] = reason
        return dict(A=phase,B=tiles,C=phase,D=phase,E=phase),info
    if ok.sum()<c['min_anchors']:
        return fallback('too few usable anchors')
    # Detect edges only on the sampled grid; never filter the Phase base image.
    kernel = np.ones((3,3),np.uint8)
    spread = cv2.dilate(p,kernel)-cv2.erode(p,kernel)
    width = max(float(np.diff(np.percentile(p[ok],[5,95]))[0]),c['min_phase_span_m'])
    weight = confidence.astype(float)/(1+(spread/(width*c['edge_fraction']))**2)
    ok &= weight > 1e-5
    w = weight[ok]
    info['anchor_mass'] = float(w.sum())
    if w.sum() < c['min_anchors']:
        return fallback('insufficient confidence after overlap and edge downweighting')
    x,y = p[ok].astype(float),t[ok].astype(float)
    lo,hi = _quantiles(x,w,[.005,.995])
    corr = _rank_corr(x,y,w)
    info.update(phase_support_m=[float(lo),float(hi)],rank_corr=corr)
    if hi-lo<c['min_phase_span_m']:
        return fallback('too little Phase depth variation')
    if corr<c['min_rank_corr']:
        return fallback('Phase and Tiles ordering is weak or reversed')
    keep = (x>=lo)&(x<=hi)
    x,y,w = x[keep],y[keep],w[keep]
    if w.sum()<c['min_anchors']:
        return fallback('too few anchors inside supported Phase interval')
    gain,offset = _affine(x,y,w,c)
    knots = np.linspace(lo,hi,c['curve_knots'])
    line = gain*knots+offset
    curve = _curve(x,y,w,knots,line,c['curve_prior']*w.sum(),c)
    yy,xx = np.nonzero(ok)
    fy = yy[keep]*step/max(1,phase.shape[0]-1)
    fx = xx[keep]*step/max(1,phase.shape[1]-1)
    grid,mass = _local(x,y,w,fy,fx,knots,curve,c)
    zc,zd,ze = _render(phase,valid,gain,offset,knots,curve,grid)
    info.update(anchors=len(x),gain=gain,offset_m=offset,phase_knots_m=knots.tolist(),
                global_curve_m=curve.tolist(),local_curves_m=grid.tolist(),
                grid_mass=mass.tolist(),nodes_using_global=int((mass<c['min_anchors']).sum()),
                max_local_change_m=float(np.abs(grid-curve).max()))
    return dict(A=phase,B=tiles,C=zc,D=zd,E=ze),info
