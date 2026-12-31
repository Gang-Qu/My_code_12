"""One scale of native patches, no DA, large windows or Joint branch."""
from itertools import islice, product

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from tile_consistency import TileConsistency
from tile_inference import _axis_weights, tile_plan
from tiles_region_joint.network import boxes
from .network import PatchEncoder, CrossAttention
from .sampling_refs import stratified_starts


VERSION = 'reference-patches-v1'
GEOMETRY = ('pipeline','reference_grid_hw','reference_patch_hw','reference_overlap_hw',
            'reference_width','reference_heads','depth_min','depth_max')


def configure(c):
    """Shared geometry for both small-patch pipelines. No large-window branch."""
    da = c['pipeline']=='reference_da'
    if not da and (not c['use_references'] or c['compare_without_references']):
        raise ValueError('reference_only requires use_references=True and compare_without_references=False')
    if c['use_global_depth'] or c['tile_bias_strength'] or c['w_region']:
        raise ValueError('Small patches have no DA overview, large-window graph or paired region loss. '
                         'Use use_global_depth=None, tile_bias_strength=None and w_region=None.')
    for key in ('reference_grid_hw','reference_patch_hw'):
        v = c[key]
        if not isinstance(v,(list,tuple)) or len(v)!=2 or any(type(i) is not int or i<1 for i in v):
            raise ValueError(f'{key} needs [height,width] with positive integer entries')
    for key in ('reference_width','reference_heads','reference_inference_batch'):
        if type(c[key]) is not int or c[key]<1:
            raise ValueError(f'{key} must be a positive integer')
    if c['reference_width'] % c['reference_heads']:
        raise ValueError('reference_width must be divisible by reference_heads')
    if c['reference_overlap_hw'] is None:
        c['reference_overlap_hw'] = [s//4 for s in c['reference_patch_hw']]
    if c['mode']=='train' and c['w_physics'] and any(r>p for r,p in zip(c['physics_roi_hw'],c['reference_patch_hw'])):
        raise ValueError('For small-patch physical loss, physics_roi_hw plus the PSF halo must fit in '
                         'reference_patch_hw. Reduce physics_roi_hw or disable w_physics.')
    c.update(tile_hw=list(c['reference_patch_hw']),overlap_hw=c['reference_overlap_hw'],
             use_global_depth=False,tile_bias_strength=0.,tile_bias_limit_m=.5,
             global_loss_weight=0.,overlap_loss_weight=0.,w_region=0.,w_scene=0.,w_boundary=0.,
             joint_controls=False,train_joint_head=False,train_tiles=c['train_tiles'] if da else 'frozen')
    tile_plan(c['tile_hw'],c)


def field_starts(hw,c,seed=None):
    # If a patch spans an entire axis there is only one legal start there.
    patch = [min(n,p) for n,p in zip(hw,c['reference_patch_hw'])]
    grid = [min(g,n-p+1) for n,p,g in zip(hw,patch,c['reference_grid_hw'])]
    starts = stratified_starts(hw,grid,patch,'cpu',seed)
    return [tuple(row) for row in starts.tolist()]


def sweep(y,c,batch,decode):
    """Stream all contiguous query patches using one fixed context for this frame."""
    plan = tile_plan(y.shape,c)
    h,w = plan['tile_hw']
    ys,xs = plan['starts_y'],plan['starts_x']
    wy,wx = _axis_weights(ys,h,y.device),_axis_weights(xs,w,y.device)
    tracker = TileConsistency(plan) if c['report_tile_consistency'] else None
    output = torch.zeros_like(y,dtype=torch.float32)
    stream = product(range(len(ys)),range(len(xs)))
    while indices := list(islice(stream,batch)):
        starts = [(ys[i],xs[j]) for i,j in indices]
        z = decode(starts)
        if z.shape != (len(starts),h,w):
            raise ValueError(f'Expected native patch depths {(len(starts),h,w)}, got {tuple(z.shape)}')
        for (i,j),(r,s),p in zip(indices,starts,z):
            if tracker is not None:
                tracker.update(i,j,p,p)
            output[r:r+h,s:s+w].addcmul_(p,wy[i][:,None]*wx[j][None,:])
    return output,tracker.result() if tracker is not None else None


def _conv(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.GroupNorm(4,cout),nn.GELU())


class ReferenceOnly(nn.Module):
    """The same patch encoder provides dense skip maps and scene-wide attention."""
    joint = False

    def __init__(self,c,dim=384):
        super().__init__()
        self.c = c
        self.encoder = PatchEncoder(dim)
        self.context = CrossAttention(dim,c['reference_width'],c['reference_heads'])
        # This decoder is trained from scratch, so attention can contribute on step 1.
        nn.init.ones_(self.context.gate)
        self.modulation = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,128))
        self.quarter = _conv(64+32,32)
        self.half_scale = _conv(32+16,16)
        self.head = nn.Sequential(_conv(16+2,8),nn.Conv2d(8,1,1))

    @staticmethod
    def _inputs(y,observed,starts,size,origin,sensor):
        valid = boxes(observed,starts,size)
        raw = boxes(y,starts,size).masked_fill(~valid,0.)
        patches = torch.stack((raw,valid.float()),1)
        centres = raw.new_tensor(starts) + raw.new_tensor(
            [o+.5*(s-1) for o,s in zip(origin,size)])
        centres = 2*centres/raw.new_tensor([max(1,n-1) for n in sensor])-1
        return patches,centres

    def forward(self,patches,centres,memory=None):
        tokens,keep,half,quarter,deep = self.encoder(patches,centres,pyramid=True)
        if memory is None:
            # All M supervised samples in one frame attend to the same M native patches.
            memory = self.context.prepare(tokens,keep)
        scene = self.context(tokens[None],memory)[0]
        scale,bias = self.modulation(scene).chunk(2,dim=-1)
        deep = deep*(1+scale.tanh()[...,None,None]) + bias[...,None,None]
        def join(x,skip):
            x = F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
            return torch.cat((x,skip),1)
        x = self.quarter(join(deep,quarter))
        x = self.half_scale(join(x,half))
        raw = self.head(join(x,patches))[:,0].float()
        return self.c['depth_min']+(self.c['depth_max']-self.c['depth_min'])*raw.sigmoid()

    def training_patches(self,y,observed,starts,size,origin,sensor):
        args = self._inputs(y,observed,starts,size,origin,sensor)
        if self.c['checkpoint_tiles'] and self.training:
            return checkpoint(self,*args,use_reentrant=False)
        return self(*args)

    @torch.no_grad()
    def reconstruct(self,y,observed,origin,sensor):
        """Reuse a deterministic token bank through all chunks of a gap-free sweep."""
        c = self.c
        size = tile_plan(y.shape,c)['tile_hw']
        batch = c['reference_inference_batch']
        with torch.autocast(y.device.type,dtype=getattr(torch,c['precision']),enabled=c['precision']!='float32'):
            tokens,keep = [],[]
            refs = field_starts(y.shape,c)
            for i in range(0,len(refs),batch):
                inputs = self._inputs(y,observed,refs[i:i+batch],size,origin,sensor)
                t,k = self.encoder(*inputs)
                tokens.append(t)
                keep.append(k)
            memory = self.context.prepare(torch.cat(tokens),torch.cat(keep))
            def decode(starts):
                return self(*self._inputs(y,observed,starts,size,origin,sensor),memory)
            return sweep(y,c,batch,decode)
