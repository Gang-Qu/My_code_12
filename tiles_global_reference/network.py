"""Global native patches condition DINOv2. The DA and DPT token grids stay intact."""
from contextlib import contextmanager, ExitStack

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from tile_inference import tiled_predict, tile_plan
from tiles_region_joint.network import predict as joint_predict, boxes
from .sampling_refs import sample_references


class PatchEncoder(nn.Module):
    """Filter the native pixels of each reference independently before pooling."""
    def __init__(self, dim):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 16, 5, 2, 2, bias=False), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 32, 3, 2, 1, bias=False), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, 1, 1, bias=False), nn.GroupNorm(8, 64), nn.GELU())
        self.token = nn.Sequential(nn.Linear(64, dim), nn.LayerNorm(dim))
        self.position = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, dim))

    def forward(self, patches, xy, *, pyramid=False):
        if pyramid:
            features = patches
            skips = []
            for i, layer in enumerate(self.spatial):
                features = layer(features)
                if i in (2,5):
                    skips.append(features)
        else:
            features = self.spatial(patches)
        mask = F.adaptive_avg_pool2d(patches[:, 1:2], features.shape[-2:])
        mass = mask.sum((-2, -1))
        pooled = (features.float() * mask).sum((-2, -1)) / mass.clamp_min(1.e-6)
        result = self.token(pooled) + self.position(xy), mass[:, 0] > 0
        return (*result, *skips, features) if pyramid else result


class CrossAttention(nn.Module):
    def __init__(self, dim, width, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width, bias=False))
        self.kv = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2*width, bias=False))
        self.out = nn.Linear(width, dim, bias=False)
        # Only the gate is zero. Its gradient can flow on the very first update.
        self.gate = nn.Parameter(torch.zeros(dim))

    def prepare(self, tokens, usable):
        m = tokens.size(0)
        kv = self.kv(tokens).view(m, 2, self.heads, -1).permute(1, 2, 0, 3)
        k, v = kv.unbind(0)
        # If every sampled patch is empty, attend to zeros (also safe on old SDPA).
        v = v * usable[None, :, None]
        keep = usable | ~usable.any()
        return k[None], v[None], keep[None, None, None, :]

    def forward(self, x, memory, *, position=None):
        n, length, _ = x.shape
        q = self.query(x if position is None else x + position).view(n, length, self.heads, -1).transpose(1, 2)
        k, v, keep = memory
        # Batch dimension broadcasts one scene's K/V over its local windows.
        a = F.scaled_dot_product_attention(q, k.to(q.dtype).expand(n,-1,-1,-1),
                                          v.to(q.dtype).expand(n,-1,-1,-1), attn_mask=keep)
        residual = self.out(a.transpose(1, 2).reshape(n, length, -1))
        return x + (residual * self.gate).to(x.dtype)


def set_da_training(tiles, mode):
    if mode not in ('frozen','decoder','all'):
        raise ValueError('train_tiles must be frozen, decoder or all')
    tiles.requires_grad_(mode=='all')
    tiles.freeze_encoder, tiles.freeze_depth = mode!='all', mode=='frozen'
    if mode=='decoder':
        tiles.da.depth_head.requires_grad_(True)
        if tiles.calibration is not None:
            tiles.calibration.requires_grad_(True)


class ReferenceTiles(nn.Module):
    def __init__(self, base, c):
        super().__init__()
        self.base = base
        self.joint = c['pipeline'] == 'joint'
        self.c = c
        tiles = self.tiles
        enc = tiles.da.pretrained
        if enc.chunked_blocks or tiles.checkpoint_activations:
            raise ValueError('Use unchunked DINO and outer checkpoint_tiles for reference attention')
        layers = c['reference_layers']
        if (not isinstance(layers, (list, tuple)) or not layers or
                any(type(i) is not int or not 1 <= i <= len(enc.blocks) for i in layers)
                or len(set(layers)) != len(layers)):
            raise ValueError(f'reference_layers must be distinct 1-based block numbers in [1,{len(enc.blocks)}]')
        width, heads = c['reference_width'], c['reference_heads']
        if type(width) is not int or type(heads) is not int or min(width,heads)<1 or width%heads:
            raise ValueError('reference_width must be a positive multiple of reference_heads')
        self.encoder = PatchEncoder(enc.embed_dim)
        self.cross = nn.ModuleDict({str(i): CrossAttention(enc.embed_dim,width,heads) for i in layers})
        self.encoder.requires_grad_(c['use_references'])
        self.cross.requires_grad_(c['use_references'])
        if self.joint:
            base.requires_grad_(c['train_joint_head'])
        set_da_training(tiles,c['train_tiles'])
        self.train()

    @property
    def tiles(self):
        return self.base.tiles if self.joint else self.base

    def memory(self, y, observed, origin, sensor, *, seed=None):
        # No label, target mask or predicted depth enters the reference sampler.
        patches, centres = sample_references(y,observed,origin,sensor,self.c['reference_grid_hw'],
                                             self.c['reference_patch_hw'],seed=seed)
        tokens, valid = self.encoder(patches,centres)
        return {i:block.prepare(tokens,valid) for i,block in self.cross.items()}

    @contextmanager
    def condition(self, memory):
        """Hooks live only on this model, for one forward. Never persist scene tensors."""
        if memory is None:
            yield
            return
        enc = self.tiles.da.pretrained
        first = 1 + enc.num_register_tokens
        with ExitStack() as stack:
            for key, layer in self.cross.items():
                def inject(module, inputs, output, adapter=layer, kv=memory[key]):
                    # No change to CLS/register slots or the ordering of patch tokens.
                    return torch.cat((output[:, :first],adapter(output[:, first:], kv)),dim=1)
                handle = enc.blocks[int(key)-1].register_forward_hook(inject)
                stack.callback(handle.remove)
            yield

    def forward(self, y, observed, origin, sensor, starts, edges, seed):
        """One training group from one frame. Rebuild K/V after every optimizer step."""
        c = self.c
        memory = self.memory(y, observed, origin, sensor, seed=seed) if c['use_references'] else None
        def invoke(fn, *args):
            # Activation recomputation must re-enter the same hooks with the same random samples.
            def forward(*inputs):
                with self.condition(memory):
                    return fn(*inputs)
            if c['checkpoint_tiles'] and self.training:
                return checkpoint(forward, *args, use_reentrant=False)
            return forward(*args)
        if self.joint:
            scene, maps = invoke(self.base, y, observed, origin, sensor, starts, edges)
            return maps['E'], maps['C'], scene, None
        size = tile_plan(y.shape, c)['tile_hw']
        origins = [(r+origin[0],s+origin[1]) for r,s in starts]
        chunk = c['tile_micro_batch']
        parts = boxes(y, starts, size)
        pieces = [invoke(self.tiles.forward_tiles, parts[i:i+chunk], origins[i:i+chunk],sensor)
                  for i in range(0,len(starts),chunk)]
        z = torch.cat(pieces, 0).float()
        coarse = None
        if c['use_global_depth']:
            from global_depth import global_hw, area_reduce, fuse_depth
            image = area_reduce(y,global_hw(y.shape,c['global_max_side']))
            coarse = invoke(self.tiles.forward_global,image,y.shape,origin,sensor)
            z = fuse_depth(z,coarse,y.shape,origin,origins,c)
        return z, None, None, coarse


@torch.no_grad()
def predict(net, frame, c, device, *, controls=False, enabled=True):
    """An inference pass owns a single reference set, independent of window batching."""
    if net.training:
        raise ValueError('Call net.eval() before deterministic inference')
    origin, sensor = frame['origin_yx'], frame['sensor_hw']
    y, valid = (torch.as_tensor(frame[k],device=device) for k in ('y','measurement_valid'))
    if c['pipeline'] == 'reference_da':
        z, report = net.reconstruct(y,valid,origin,sensor,enabled=enabled and c['use_references'])
        return z.cpu().numpy(), report, None
    if c['pipeline'] == 'reference_only':
        if not enabled or controls:
            raise ValueError('reference_only requires its small patches and has no Joint outputs')
        z, report = net.reconstruct(y,valid,origin,sensor)
        return z.cpu().numpy(), report, None
    with torch.autocast(y.device.type, dtype=getattr(torch,c['precision']), enabled=c['precision']!='float32'):
        memory = net.memory(y,valid,origin,sensor) if enabled and c['use_references'] else None
    with net.condition(memory):
        if net.joint:
            maps, edge, plan, report = joint_predict(net.base,y,valid,origin,sensor,final_only=not controls)
            return maps['E'], report, ((maps,edge,plan) if controls else None)
        report = {} if c['report_tile_consistency'] else None
        with torch.autocast(y.device.type, dtype=getattr(torch,c['precision']), enabled=c['precision']!='float32'):
            z = tiled_predict(net.tiles,y,c,origin,sensor,diagnostics=report)
        return z.cpu().numpy(), (report or {}).get('tile_consistency'), None
