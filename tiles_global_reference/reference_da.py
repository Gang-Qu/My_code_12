"""Native field samples -> shared DINOv2 -> cross-patch context -> original DPT."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from data import model_input
from model import load_matching_tensors
from tile_inference import tile_plan
from tiles_region_joint.network import boxes
from .network import CrossAttention, set_da_training
from .reference_only import (GEOMETRY as PATCH_GEOMETRY, VERSION as CNN_VERSION,
                             configure, field_starts, sweep)
from .weights import build_base, load_base


VERSION = 'reference-da-patches-v1'
GEOMETRY = PATCH_GEOMETRY + ('da_context_levels',)


def restore_da(c,path,ck,*,reference_version):
    """Import a matching full DA, never fall back to random DINO or DPT weights."""
    trained = ck.get('version') == VERSION
    if c['pipeline'] not in ('auto','reference_da'):
        raise ValueError('This checkpoint requires pipeline=reference_da or auto')
    if c['resume'] and not trained:
        raise ValueError('Only a trained reference_da checkpoint supports resume=True in this mode')
    c['pipeline'] = 'reference_da'
    if trained:
        if c['weights_kind'] not in ('auto','reference_da') or ck['geometry']['pipeline'] != 'reference_da':
            raise ValueError('Expected weights_kind=auto or reference_da and a reference_da checkpoint')
        for key in GEOMETRY:
            if key == 'reference_overlap_hw' and c[key] is not None and not c['resume']:
                continue
            c[key] = ck['geometry'][key]
    configure(c)
    if type(c['da_patch_micro_batch']) is not int or c['da_patch_micro_batch'] < 1:
        raise ValueError('da_patch_micro_batch must be a positive integer')
    options = dict(c,pipeline='tiles')
    if trained:
        arch = ck['tiles_config']
        net = PatchDA(build_base(options,arch),c)
        report = load_matching_tensors(net,ck['model'],strict=True,source=str(path))
        report.update(weights_kind='reference_da',reasons=[],skipped_source_numel=0)
    else:
        if ck.get('version') == reference_version:
            if c['weights_kind'] not in ('auto','reference'):
                raise ValueError('Use weights_kind=auto or reference to import a previous scheme E model')
            arch = ck['tiles_config']
            base = build_base(options,arch)
            prefix = 'base.tiles.' if ck['geometry']['pipeline']=='joint' else 'base.'
            state = {k[len(prefix):]:v for k,v in ck['model'].items() if k.startswith(prefix)}
            report = load_matching_tensors(base,state,strict=True,source=str(path)+' [DA]')
            skipped = {k:v.numel() for k,v in ck['model'].items() if not k.startswith(prefix)}
            report.update(weights_kind='reference',skipped_source=skipped,
                          skipped_source_numel=sum(skipped.values()),
                          reasons=['提取原方案 E 的完整局部 DA，跳过旧 CNN、注意力及可选 Joint 模块'])
        else:
            if ck.get('version') == CNN_VERSION:
                raise ValueError('reference_only has no DINOv2 or DPT weights. Supply DA V2, Tiles or Joint.')
            base,arch,report = load_base(options,path,ck)
        if arch.get('da_model_type','metric')=='relative' and report['weights_kind']=='official':
            if c['mode']!='train' or c['train_tiles']=='frozen':
                raise ValueError('Relative DA has no trained metric converter. Train with train_tiles=decoder or all first.')
        net = PatchDA(base,c)
        report['reasons'].append('新增位置嵌入及跨块注意力，残差门控从零开始')
    report.update(source=str(path.resolve()),pipeline='reference_da')
    return net,arch,report


class PatchDA(nn.Module):
    """No image mosaic. Each patch is one DA sample and one query into its frame."""
    joint = False

    def __init__(self,tiles,c):
        super().__init__()
        self.c = c
        self.tiles = tiles
        set_da_training(tiles,c['train_tiles'])
        levels = c['da_context_levels']
        if (not isinstance(levels,(list,tuple)) or not levels or
                any(type(i) is not int or i not in range(1,5) for i in levels) or
                len(set(levels))!=len(levels)):
            raise ValueError('da_context_levels must contain distinct 1-based DPT levels in [1,4]')
        dim = tiles.da.pretrained.embed_dim
        self.position = nn.Sequential(nn.Linear(2,32),nn.GELU(),nn.Linear(32,dim))
        self.cross = nn.ModuleDict({str(i):CrossAttention(dim,c['reference_width'],c['reference_heads'])
                                    for i in levels})
        self.position.requires_grad_(c['use_references'])
        self.cross.requires_grad_(c['use_references'])
        self.train()

    def _invoke(self,fn,*args):
        if self.training and self.c['checkpoint_tiles']:
            return checkpoint(fn,*args,use_reentrant=False)
        return fn(*args)

    def _encode(self,raw,absolute,sensor):
        """Same padding, pixel coordinates, normalization and feature taps as DepthModel."""
        h,w = raw.shape[-2:]
        pad = (0,-w%14,0,-h%14)
        rgb = model_input(F.pad(raw,pad))
        coord = None
        if self.tiles.coord_embed is not None:
            r = absolute[:,0,None,None]+torch.arange(h,device=raw.device)[None,:,None]
            s = absolute[:,1,None,None]+torch.arange(w,device=raw.device)[None,None,:]
            # Match DepthModel.predict_parts' channels-last layout as well as its units.
            xy = torch.stack(torch.broadcast_tensors(r,s),dim=-1)
            scale = raw.new_tensor([max(n-1,1) for n in sensor])
            grid = (2*xy/scale-1).permute(0,3,1,2)
            coord = self.tiles.coord_embed(F.pad(grid,pad)).flatten(2).transpose(1,2)
        da = self.tiles.da
        return da.pretrained.get_intermediate_layers(
            rgb,da.intermediate_layer_idx[da.encoder],return_class_token=True,coord_tokens=coord)

    def _features(self,y,starts,size,origin,sensor):
        raw = boxes(y,starts,size)
        absolute = raw.new_tensor(starts) + raw.new_tensor(origin)
        features = self._invoke(self._encode,raw,absolute,sensor)
        centre = absolute + raw.new_tensor([(s-1)*.5 for s in size])
        norm = 2*centre/raw.new_tensor([max(n-1,1) for n in sensor])-1
        return raw,features,norm

    def _summarize(self,features,centres,observed):
        # Only measured pixels count. Pad invalid area to match DINO's 14-pixel cells.
        h,w = observed.shape[-2:]
        mask = F.pad(observed[:,None].float(),(0,-w%14,0,-h%14))
        weight = F.avg_pool2d(mask,14,14).flatten(2).transpose(1,2)
        total = weight.sum(1)
        valid = total[:,0]>0
        weight = weight / total[:,None].clamp_min(1.e-8)
        pos = self.position(centres)
        tokens = {i:(features[int(i)-1][0].float()*weight).sum(1)+pos for i in self.cross}
        return tokens,valid

    def _bank(self,summaries):
        # One bank for the frame, independent of the DA microbatch partition.
        keep = torch.cat([valid for _,valid in summaries])
        return {i:layer.prepare(torch.cat([t[i] for t,_ in summaries]),keep)
                for i,layer in self.cross.items()}

    def _decode(self,raw,features,centres,bank):
        h,w = raw.shape[-2:]
        inputs = list(features)
        if bank is not None:
            pos = self.position(centres)[:,None]
            for i,layer in self.cross.items():
                k = int(i)-1
                patch,cls = inputs[k]
                inputs[k] = (layer(patch,bank[i],position=pos),cls)
        da = self.tiles.da
        out = da.depth_head(inputs,(h+13)//14,(w+13)//14)
        if da.max_depth is not None:
            out = out*da.max_depth
        z = out[:,0,:h,:w].float()
        if self.tiles.calibration is not None:
            z = self.tiles.calibration(z)
        if self.tiles.refiner is not None:
            z = z+self.tiles.refiner(torch.stack((z,raw),dim=1))[:,0].float()
        return z

    def training_patches(self,y,observed,starts,size,origin,sensor):
        # Compute all four levels only once per patch and retain them until decoding.
        batch = self.c['da_patch_micro_batch']
        groups,summaries = [],[]
        for start in range(0,len(starts),batch):
            chunk = starts[start:start+batch]
            group = self._features(y,chunk,size,origin,sensor)
            groups.append(group)
            if self.c['use_references']:
                summaries.append(self._summarize(group[1],group[2],boxes(observed,chunk,size)))
        bank = self._bank(summaries) if summaries else None
        return torch.cat([self._invoke(self._decode,*group,bank) for group in groups])

    @torch.no_grad()
    def reconstruct(self,y,observed,origin,sensor,*,enabled):
        c = self.c
        size = tile_plan(y.shape,c)['tile_hw']
        batch = c['reference_inference_batch']
        with torch.autocast(y.device.type,dtype=getattr(torch,c['precision']),enabled=c['precision']!='float32'):
            bank = None
            if enabled:
                refs = field_starts(y.shape,c)
                summaries = []
                for start in range(0,len(refs),batch):
                    chunk = refs[start:start+batch]
                    _,features,centres = self._features(y,chunk,size,origin,sensor)
                    summaries.append(self._summarize(features,centres,boxes(observed,chunk,size)))
                bank = self._bank(summaries)
            def decode(starts):
                return self._decode(*self._features(y,starts,size,origin,sensor),bank)
            return sweep(y,c,batch,decode)
