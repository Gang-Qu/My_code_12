"""One full-ROI gray encoder, a shared Tiles DA and a differentiable window graph."""
import itertools
import torch
from torch import nn
from torch.nn import functional as F

from tile_inference import tile_plan, _axis_weights
from tile_consistency import TileConsistency
from tile_training import training_windows


def pool(a, step):
    return F.avg_pool2d(a, step, step, ceil_mode=True, count_include_pad=False)


def adjacent(a, axis):
    return a.narrow(axis, 1, a.size(axis)-1) - a.narrow(axis, 0, a.size(axis)-1)


def _centers(length, s, device):
    start = torch.arange(0, length, s, device=device, dtype=torch.float32)
    return .5 * (start + (start+s).clamp_max(length) - 1)


def _xy(hw, origin, sensor, step, device):
    axes = [(a+_centers(n, step, device))*(2/max(1, m-1))-1
            for n, a, m in zip(hw, origin, sensor)]
    return torch.stack(torch.meshgrid(*axes, indexing='ij'), 0)[None]


def _sum_pair(x, w, k):
    # Undirected links between sites i and i+k along the last dimension.
    return (F.pad(w*x[..., k:], (0,k)) + F.pad(w*x[..., :-k], (k,0)),
            F.pad(w, (0,k)) + F.pad(w, (k,0)))


def propagate(seed, strength, logits, support, hops, variant):
    """Normalized, anchored messages. No wrap-around, no jumps across invalid cells."""
    if variant not in ('C','D','E'):
        raise ValueError('variant must be C, D or E')
    if variant == 'C':
        return seed
    barriers = []
    for ch in (0,1):
        e = logits[:, ch:ch+1]
        ok = support
        if ch:
            e, ok = e.transpose(-2,-1), ok.transpose(-2,-1)
        available = ok[..., :-1] & ok[..., 1:]
        prob = e[..., :-1].sigmoid() if variant == 'E' else torch.zeros_like(e[..., :-1])
        barriers.append(torch.where(available, prob, torch.ones_like(prob)))
    value = seed
    for k in hops:
        numerator = strength*seed
        denom = strength
        for ch, barrier in enumerate(barriers):
            if barrier.size(-1) < k:
                continue
            # Pool every crossed edge, including the first and the final one.
            blocked = F.max_pool2d(barrier, (1,k), stride=1) if k > 1 else barrier
            w = (1.-blocked).square()
            x = value if ch == 0 else value.transpose(-2,-1)
            num, mass = _sum_pair(x, w, k)
            numerator = numerator + (num if ch == 0 else num.transpose(-2,-1))
            denom = denom + (mass if ch == 0 else mass.transpose(-2,-1))
        value = numerator / denom
    return value


def lattice(ys, xs):
    """Row-major windows and only horizontal/vertical neighbours."""
    starts = list(itertools.product(ys, xs))
    edges = []
    for k in range(len(starts)):
        if k % len(xs):
            edges.append((k-1,k))
        if k >= len(xs):
            edges.append((k-len(xs),k))
    return starts, edges


def training_groups(valid,c,epoch,index):
    """Extend a native random overlap pair into a connected 2x2 layout if requested."""
    cfg = dict(c,batch_size=2,overlap_loss_weight=1.)
    plan = tile_plan(valid.shape,c)
    size, stride = plan['tile_hw'],plan['stride_hw']
    for batch in training_windows(valid,cfg,epoch,index):
        axes = [sorted({p[a] for p in batch}) for a in range(2)]
        if c['layout']=='quad' and len(batch)==2:
            axis = int(len(axes[0])==2)
            base = axes[axis][0]
            limit = valid.shape[axis]-size[axis]
            choices = [max(0,base-stride[axis]),min(limit,base+stride[axis])]
            for other in sorted(choices,key=lambda q:abs(q-base),reverse=True):
                if other == base:
                    continue
                side = [(other,x) if axis==0 else (x,other) for x in axes[1-axis]]
                if any(valid[y:y+size[0],x:x+size[1]].any() for y,x in side):
                    axes[axis] = sorted((base,other))
                    break
        yield lattice(*axes)


def boxes(a, starts, size):
    h,w = size
    return torch.stack([a[y:y+h,x:x+w] for y,x in starts])


def _block(i,o,stride=1):
    return nn.Sequential(nn.Conv2d(i,o,3,stride,1,bias=False),nn.GroupNorm(4,o),nn.SiLU())


def _axis_grid(values, centers):
    """Continuous pixel coordinates -> align_corners=False including a short final bin."""
    j = torch.searchsorted(centers, values.contiguous()).clamp_max(centers.numel()-1)
    i = (j-1).clamp_min(0)
    t = ((values-centers[i])/(centers[j]-centers[i]).clamp_min(.5)).clamp(0.,1.)
    return (i+t+.5)*(2./centers.numel())-1


def _aligned(field, starts, tile_hw, frame_hw, step):
    a = torch.as_tensor(starts,device=field.device, dtype=torch.float32)
    coords = []
    for k, (n, m) in enumerate(zip(tile_hw, frame_hw)):
        pos = a[:,k,None]+_centers(n,step,field.device)[None]
        coords.append(_axis_grid(pos,_centers(m,step,field.device)))
    y,x = coords
    grid = torch.stack(torch.broadcast_tensors(x[:,None,:],y[:,:,None]),-1)
    # One sampling call without making a full-field copy for every active tile.
    result = F.grid_sample(field,grid.flatten(0,1)[None],align_corners=False,padding_mode='border')
    return result[0].reshape(field.size(1),len(starts),y.size(1),x.size(1)).transpose(0,1)


def _lift(field, size, step):
    axes = [_axis_grid(torch.arange(n,device=field.device,dtype=torch.float32),
                       _centers(n,step,field.device)) for n in size]
    grid = torch.stack(torch.broadcast_tensors(axes[1][None,:],axes[0][:,None]),-1)
    return F.grid_sample(field,grid[None].expand(len(field),-1,-1,-1),
                         align_corners=False,padding_mode='border')[:,0]


def _views(a, starts, pair):
    i,j = pair
    y,x = starts[i]
    u,v = starts[j]
    h,w = a.shape[-2:]
    dy,dx = u-y,v-x
    if not (0<=dy<h and 0<=dx<w):
        raise ValueError(f'Expected ordered overlapping neighbours, got {starts[i]}, {starts[j]}')
    return a[i,dy:,dx:],a[j,:h-dy,:w-dx]


class WindowGraph(nn.Module):
    """Learn reliable edges. Solve only a small anchored system, inside the forward pass."""
    def __init__(self):
        super().__init__()
        self.trust = nn.Sequential(nn.Linear(3,12),nn.SiLU(),nn.Linear(12,1))

    def forward(self,z,measured,starts,edges,strength):
        if not edges or not strength:
            return z.new_zeros(len(z))
        scores = []
        for pair in edges:
            a,b = _views(z,starts,pair)
            va,vb = _views(measured,starts,pair)
            ok = va & vb
            n = ok.sum()
            delta = (a-b).masked_fill(~ok,0.)
            mean = delta.sum()/n.clamp_min(1)
            spread = (delta-mean).abs().masked_fill(~ok,0.).sum()/n.clamp_min(1)
            scores.append(torch.stack([mean,spread,n.float()/delta.numel()]))
        stats = torch.stack(scores)
        w = strength*F.softplus(self.trust(stats.abs())[:,0])*stats[:,2]
        ij = torch.as_tensor(edges,device=z.device)
        eye = torch.eye(len(z),device=z.device,dtype=z.dtype)
        incidence = eye[ij[:,0]]-eye[ij[:,1]]
        # argmin_b ||b||^2 + sum_ij w_ij (b_i - b_j + mean(z_i-z_j))^2.
        # Identity fixes the common-offset ambiguity, even for disconnected windows.
        wt = incidence.T*w[None]
        return torch.linalg.solve(eye+wt@incidence,-(wt@stats[:,0]))


class GrayTiles(nn.Module):
    def __init__(self,tiles,c):
        super().__init__()
        if tiles.backend!='da':
            raise ValueError('tiles_checkpoint must be a full My_code_12 Tiles DA checkpoint')
        self.tiles = tiles
        self.c = c
        self.step = c['cell_px']
        mode = c['train_tiles']
        if mode not in ('frozen','decoder','all'):
            raise ValueError("train_tiles must be 'frozen', 'decoder' or 'all'")
        tiles.requires_grad_(mode=='all')
        tiles.freeze_encoder, tiles.freeze_depth = mode!='all',mode=='frozen'
        if mode=='decoder':
            tiles.da.depth_head.requires_grad_(True)
            if tiles.calibration is not None:
                tiles.calibration.requires_grad_(True)
        # A hook reads the exact local hidden tensor once per forward.
        tiles.checkpoint_activations = False
        self.stem = _block(7,16)
        self.encoder = nn.Sequential(_block(16,24,2),_block(24,32,2),_block(32,32))
        self.context = _block(16+32+32,24)
        self.scene_depth = nn.Conv2d(24,1,1)
        self.edges = nn.Conv2d(24,2,1)
        nn.init.constant_(self.edges.bias,-2.)
        self.local = nn.Sequential(_block(32+24+3,32),_block(32,16),nn.Conv2d(16,3,1))
        nn.init.normal_(self.local[-1].weight,std=.003)
        with torch.no_grad():
            self.local[-1].bias.copy_(torch.tensor([-3.,0.,0.]))
        self.graph = WindowGraph()
        self.train()

    def train(self,mode=True):
        super().train(mode)
        if self.c['train_tiles']=='frozen':
            self.tiles.eval()
        return self

    def overview(self,y,observed,origin,sensor):
        s = self.step
        m = observed.float()
        cover = pool(m[None,None],s)
        def average(a):
            return pool((a*m)[None,None],s)/cover.clamp_min(1.e-8)
        gray = average(y)
        contrast = (average(y.square())-gray.square()).clamp_min(0).sqrt()
        dx = F.pad((y[:,1:]-y[:,:-1]).abs()*m[:,1:],(0,1))
        dy = F.pad((y[1:]-y[:-1]).abs()*m[1:],(0,0,0,1))
        xy = _xy(y.shape,origin,sensor,s,y.device)
        x = self.stem(torch.cat([gray,contrast,average(dx),average(dy),cover,xy],1))
        down = self.encoder(x)
        feature = self.context(torch.cat([x,F.interpolate(down,size=x.shape[-2:],mode='bilinear',
                                  align_corners=False),down.mean((-2,-1),keepdim=True).expand(
                                      -1,-1,*x.shape[-2:])],1))
        z = self.c['depth_min'] + self.scene_depth(feature).sigmoid()*(
            self.c['depth_max']-self.c['depth_min'])
        edge = self.edges(feature)
        return dict(depth=z,edge=edge,coverage=cover,hw=y.shape,
                    context=torch.cat([feature,z,edge],1))

    def _da(self,parts,origins,sensor):
        hidden = []
        def collect(module,args,activation):
            hidden.append(pool(activation[...,:parts.size(1),:parts.size(2)].float(),self.step))
        dtype = self.c['precision']
        tap = self.tiles.da.depth_head.scratch.output_conv2[1]
        with tap.register_forward_hook(collect), torch.autocast(
                parts.device.type, dtype=getattr(torch,dtype), enabled=dtype!='float32'):
            raw = self.tiles.forward_tiles(parts,origins,sensor)
        if len(hidden)!=1:
            raise RuntimeError('Expected one DA response per local microbatch')
        return raw.float(),hidden[0]

    def windows(self,scene,parts,valid,starts,origin,sensor,controls=False):
        """Use only the full measurement and local crops. No training mask or GT."""
        s = self.step
        offsets = [(origin[0]+y,origin[1]+x) for y,x in starts]
        raw,features = self._da(parts,offsets,sensor)
        shape = raw.shape[-2:]
        context = _aligned(scene['context'],starts,shape,scene['hw'],s)
        feat,z,barrier = context.split((24,1,2),dim=1)
        mask = valid[:,None].float()
        cover = pool(mask,s)
        local = pool(raw[:,None]*mask,s)/cover.clamp_min(1.e-8)
        mix,adjust,anchor = self.local(torch.cat([features,feat,local,z,cover],1)).chunk(3,1)
        supported = cover>=self.c['cell_min_valid']
        delta = torch.where(supported, mix.sigmoid()*(z-local)+adjust, 0.)
        strength = .1+3.*anchor.sigmoid()
        result = {'A':raw}
        for key in ('B','C','D') if controls else ('C',):
            variant = {'B':'C','C':'E','D':'D'}[key]
            bias = propagate(delta,strength,barrier,supported,self.c['hops'],variant)
            result[key] = raw + _lift(bias,shape,s)*valid
        return result

    def forward(self,y,observed,origin,sensor,starts,edges,controls=False):
        """One scene pass, microbatched DA passes, then a common correction graph."""
        scene = self.overview(y,observed,origin,sensor)
        h,w = tile_plan(y.shape,self.c)['tile_hw']
        size = self.c['tile_micro_batch'] if self.training else self.c['inference_batch_size']
        outputs = {}
        masks = boxes(observed,starts,(h,w))
        for i in range(0,len(starts),size):
            group = starts[i:i+size]
            local = self.windows(scene,boxes(y,group,(h,w)),masks[i:i+size],group,origin,sensor,controls)
            for key,value in local.items():
                outputs.setdefault(key,[]).append(value)
        out = {k:torch.cat(v) for k,v in outputs.items()}
        for src,dst in (('C','E'),('D','D')) if controls else (('C','E'),):
            shift = self.graph(out[src],masks,starts,edges,self.c['graph_strength'])
            out[dst] = out[src]+shift[:,None,None]*masks
        for k in out:
            if k!='A':
                out[k] = torch.where(masks,F.softplus(out[k],beta=12.),out['A'])
        return scene,out


def supervision(scene,gt,valid,c):
    """Whole-image coarse metric and directional boundary losses, training only."""
    s = c['cell_px']
    cover = pool(valid[None,None].float(),s)
    target = pool(torch.where(valid,gt,0.)[None,None],s)/cover.clamp_min(1.e-8)
    good = (cover>=c['cell_min_valid']) & (cover>=scene['coverage']*c['target_coverage'])
    def mean(x,m):
        return torch.where(m,x,0.).sum()/m.sum().clamp_min(1)
    scene_l1 = mean((scene['depth']-target).abs(),good)
    terms = []
    for ch,axis in enumerate((-1,-2)):
        d = adjacent(target,axis)
        ok = good.narrow(axis,0,d.size(axis)) & good.narrow(axis,1,d.size(axis))
        label = (d.abs()>=c['edge_gap_m']).float()
        logit = scene['edge'][:,ch:ch+1].narrow(axis,0,d.size(axis))
        bce = F.binary_cross_entropy_with_logits(logit,label,reduction='none')
        terms.append(mean(bce*(1+(c['edge_positive_weight']-1)*label),ok))
    return scene_l1,sum(terms)*.5


@torch.no_grad()
def predict(net,y,observed,origin,sensor,*,final_only=False):
    """Fuse full-resolution windows. Training previews only need the final E map."""
    plan = tile_plan(y.shape,net.c)
    starts,edges = lattice(plan['starts_y'],plan['starts_x'])
    scene,windows = net(y,observed,origin,sensor,starts,edges,controls=not final_only)
    if final_only:
        windows = {'E':windows['E']}
    th,tw = plan['tile_hw']
    wy = _axis_weights(plan['starts_y'],th,y.device)
    wx = _axis_weights(plan['starts_x'],tw,y.device)
    tracker = None if final_only else TileConsistency(plan)
    out = {k:torch.zeros_like(y) for k in windows}
    for n,(r,s) in enumerate(starts):
        i,j = divmod(n,len(wx))
        if tracker is not None:
            tracker.update(i,j,windows['A'][n],windows['E'][n])
        blend = wy[i][:,None]*wx[j][None,:]
        for key,z in windows.items():
            out[key][r:r+th,s:s+tw].addcmul_(z[n],blend)
    if final_only:
        return {'E':out['E'].cpu().numpy()},None,plan,None
    edge = scene['edge'][0].sigmoid()
    edge[0,:,-1] = edge[1,-1,:] = 0
    return ({k:out[k].cpu().numpy() for k in 'ABCDE'},edge.amax(0).cpu().numpy(),
            plan,tracker.result())
