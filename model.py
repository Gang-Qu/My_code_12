from pathlib import Path
import sys,torch
sys.path.insert(0,str(Path(__file__).parent/'da_vendor'))
from refiner import FrameRefiner

def configure_attention(net,backend):
    """Select implementation only; state_dict names/shapes remain unchanged."""
    from depth_anything_v2.dinov2_layers.attention import Attention
    if backend not in ('sdpa','original'):
        raise ValueError(f'attention_backend={backend!r}，要求sdpa或original')
    if backend=='sdpa' and not hasattr(torch.nn.functional,'scaled_dot_product_attention'):
        raise RuntimeError('attention_backend=sdpa需要PyTorch>=2.0；可设置original恢复原实现')
    for layer in net.modules():
        if isinstance(layer,Attention):
            layer.use_sdpa=(backend=='sdpa')

from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F

from data import model_input
from global_depth import sensor_coordinates
from settings import tiled
from sampling import LEARNED_RULE, LearnedMask, fixed_coords, restore

SPECS = {'vits': (64, [48, 96, 192, 384]), 'vitb': (128, [96, 192, 384, 768]),
         'vitl': (256, [256, 512, 1024, 1024])}


def _yolo_adapter():
    """Only the YOLO backend needs the local adapter and its optional dependencies."""
    try:
        import yolo_depth
    except ModuleNotFoundError as exc:
        if exc.name != 'yolo_depth':
            raise
        path = Path(__file__).resolve().with_name('yolo_depth.py')
        raise ModuleNotFoundError(
            f"depth_backend='yolo' 无法导入本地模块 yolo_depth.py，请检查 {path}。"
            "使用 DA 时请设置 depth_backend='da'，并确认推理检查点属于 DA。",
            name='yolo_depth',
        ) from exc
    return yolo_depth


def _parameter_counts(module, names):
    """Count model parameters once, even if loaded through an alias or several files."""
    selected = {id(p) for key, p in module.named_parameters(remove_duplicate=False) if key in names}
    total = loaded = 0
    for p in module.parameters():
        total += p.numel()
        if id(p) in selected:
            loaded += p.numel()
    return dict(loaded_numel=loaded, total_numel=total, skipped_numel=total-loaded)


def load_matching_tensors(module, state, strict, skip_prefixes=(), *, source=None):
    """Compare against this module's namespace before copying any tensors."""
    if not isinstance(state, dict):
        raise ValueError('Expected a state_dict mapping parameter names to tensors')
    target = module.state_dict()
    matched = {}
    mismatches = {}
    incompatible = []
    for name in sorted(target.keys() & state.keys()):
        value = state[name]
        if name.startswith(skip_prefixes) or not torch.is_tensor(value):
            incompatible.append(name)
        elif value.shape != target[name].shape:
            mismatches[name] = dict(source=list(value.shape), target=list(target[name].shape))
        else:
            matched[name] = value
    if strict and skip_prefixes and any(name.startswith(skip_prefixes) for name in incompatible):
        raise ValueError('Strict loading cannot skip matching keys by prefix')
    module.load_state_dict(state if strict else matched, strict=strict)
    report = dict(loaded=sorted(matched), missing=sorted(target.keys() - state.keys()),
                  unexpected=sorted(state.keys() - target.keys()), shape_mismatch=mismatches,
                  incompatible=sorted(incompatible), **_parameter_counts(module, matched))
    skipped = len(report['unexpected']) + len(mismatches) + len(incompatible)
    line = (f"[weights] {source or type(module).__name__} "
            f"加载参数 {report['loaded_numel']:,}/{report['total_numel']:,} (numel)")
    if skipped or report['missing'] or report['skipped_numel']:
        line += (f"，未加载参数 {report['skipped_numel']:,}，缺失键 {len(report['missing'])}，"
                 f"跳过源键 {skipped}（多余 {len(report['unexpected'])}，形状不符 {len(mismatches)}，"
                 f"配置不兼容或非张量 {len(incompatible)}）")
    print(line, flush=True)
    return report


def load_training_weights(net, c):
    """Load matching tensors in priority order and record the source for each depth weight."""
    backend = c.get('depth_backend', 'da')
    predictor = getattr(net, backend)
    priority_key = f'{backend}_weight_priority'
    priority = c.get(priority_key, True)
    if type(priority) is not bool:
        raise ValueError(f'{priority_key} must be True or False')
    strict = c.get('strict_weight_load', False)
    if type(strict) is not bool:
        raise ValueError('strict_weight_load must be True or False')
    mode = c.get('da_model_type', 'metric')
    weights_key = 'relative_da_weights' if mode == 'relative' else 'da_weights'
    if backend == 'yolo':
        weights_key = f"yolo_{c['yolo_size']}_weights"
    order = ('checkpoint', weights_key) if priority else (weights_key, 'checkpoint')
    if backend in ('psf_lite', 'psf_corr', 'psf_dpt'):
        # No external weight source. Ignore DA/YOLO settings left in the same config.
        order = ('checkpoint',)
        if not c.get('checkpoint'):
            if c.get(f'freeze_{backend}') or c.get('freeze_encoder'):
                raise ValueError(f'Cannot freeze randomly initialized {backend} weights. '
                                 f'Set checkpoint or disable freeze_encoder and freeze_{backend}.')
            total = sum(p.numel() for p in net.parameters())
            print(f"[weights] {backend} 从头训练，加载参数 0/{total:,} (numel)，未指定 checkpoint", flush=True)
            return {'loaded_numel': 0, 'total_numel': total, 'skipped_numel': total,
                    'sources': {}, 'details': {}, f'final_{backend}_source': 'initialization',
                    f'{backend}_tensor_sources': dict.fromkeys(predictor.state_dict(), 'initialization')}
    sources = {key: str(Path(c[key]).expanduser().resolve()) for key in order if c.get(key)}
    if not sources:
        raise ValueError(f'Set {weights_key} or checkpoint in settings.py')
    details = {}
    loaded_keys = set()
    owners = dict.fromkeys(predictor.state_dict(), 'initialization')
    prefix = backend + '.'
    for key, path in sources.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f'{key}: {path}')
        ignored = []
        if key != 'checkpoint' and backend == 'yolo':
            state, ignored = _yolo_adapter().official_state(path, c['yolo_size'])
        else:
            state = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(state, dict):
            raise ValueError(f'{key}: expected a weight or checkpoint dictionary in {path}')
        if key == 'checkpoint':
            if not {'model', 'config'} <= state.keys():
                raise ValueError('checkpoint must be a My_code_12 training file containing model and config')
            saved = state['config']
            differences = []
            other_backend = saved.get('depth_backend', 'da') != backend
            if backend in ('psf_lite', 'psf_corr', 'psf_dpt') and other_backend:
                raise ValueError(f"{backend} requires a {backend} checkpoint. Set checkpoint=None to train from scratch.")
            if backend in ('psf_corr', 'psf_dpt'):
                # Identical matrix sizes do not imply identical lag or depth semantics.
                defaults = dict(psf_depth_bins=43, depth_min=None, depth_max=None)
                if backend == 'psf_dpt':
                    defaults.update(psf_dpt_width=32, psf_dpt_use_corr=True)
                else:
                    defaults.update(psf_corr_width=16)
                wrong = [k for k, v in defaults.items() if saved.get(k, v) != c.get(k, v)]
                optical = backend == 'psf_corr' or c.get('psf_dpt_use_corr', True)
                lags = (2, 3, 5, 7)
                if optical and tuple(saved.get('psf_corr_lags', lags)) != tuple(c.get('psf_corr_lags', lags)):
                    wrong.append('psf_corr_lags')
                if wrong:
                    raise ValueError(f"{backend} checkpoint differs in {wrong}. Match settings or set checkpoint=None.")
                if optical and saved.get('psf_noise_floor', .01) != c.get('psf_noise_floor', .01):
                    differences.append('psf_noise_floor')
                    print('[weights] psf_noise_floor 与检查点不同，训练将使用当前设置。', flush=True)
            if backend == 'psf_lite' and saved.get('psf_lite_width', 16) != c.get('psf_lite_width', 16):
                raise ValueError("psf_lite_width differs from checkpoint. Match the width or use checkpoint=None.")
            if (backend == 'psf_lite' and saved.get('psf_lite_contrast_gain', 0.) !=
                    c.get('psf_lite_contrast_gain', 0.)):
                differences.append('psf_lite_contrast_gain')
                print('[weights] psf_lite_contrast_gain 与检查点不同，训练将使用当前设置。', flush=True)
            if other_backend:
                differences.append('depth_backend')
            elif backend == 'yolo' and saved.get('yolo_size') != c['yolo_size']:
                differences.append('yolo_size')
            if backend == 'da' and saved.get('da_model_type', 'metric') != mode:
                differences.append('da_model_type')
            if backend == 'da' and mode == 'metric' and saved.get('metric_max_depth') != c['metric_max_depth']:
                differences.append('metric_max_depth')
            skip_prefixes = ('coord_embed.',) if other_backend else ()
            old_sensor = tiled(saved) or saved.get('phase_arch') == 'fusion'
            new_sensor = tiled(c) or c.get('phase_arch') == 'fusion'
            if (old_sensor != new_sensor and saved.get('use_coordinate_prior')
                    and c.get('use_coordinate_prior')):
                differences.append('coordinate prior (sensor vs crop coordinates)')
                skip_prefixes += ('coord_embed.',)
            if c.get('phase_arch') == 'fusion' and saved.get('phase_arch') == 'fusion':
                keys = dict(phase_feature_channels=4, phase_fusion_width=24, phase_use_corr=True,
                            use_coordinate_prior=True, psf_noise_floor=.01)
                if c.get('phase_use_corr', True):
                    keys['psf_corr_lags'] = [2, 3, 5, 7]
                changed = [k for k, v in keys.items() if saved.get(k, v) != c.get(k, v)]
                if changed:
                    differences.append('fusion settings: ' + ', '.join(changed))
                    print(f'[weights] 融合配置变化 {changed}，跳过 phase_fusion.*，重新训练该分支。', flush=True)
                    skip_prefixes += ('phase_fusion.',)
            if c['phase_mask_mode'] == 'learned' and (
                state.get('rule') != LEARNED_RULE or any(
                    saved.get(k) != c[k] for k in ('phase_mask_seed', 'phase_grid_xy', 'mask_tile_hw')
                )
            ):
                differences.append('learned sampling layout')
                skip_prefixes += ('mask.',)
            if strict and differences:
                raise ValueError(f"checkpoint differs from settings.py: {', '.join(differences)}")
            detail = load_matching_tensors(net, state['model'], strict, skip_prefixes, source=key)
            loaded_keys.update(detail['loaded'])
            detail['config_differences'] = differences
            names = (name[len(prefix):] for name in detail['loaded'] if name.startswith(prefix))
        else:
            detail = load_matching_tensors(predictor, state.get('state_dict', state), strict, source=key)
            loaded_keys.update(prefix + name for name in detail['loaded'])
            if ignored:
                detail['unused_release_tensors'] = ignored
                print(f"[weights] {key} 跳过发行版中未使用的细化块键 {len(ignored)}", flush=True)
            names = detail['loaded']
        owners.update(dict.fromkeys(names, key))
        details[key] = detail
        del state
    if not any(detail['loaded'] for detail in details.values()):
        raise ValueError(f'没有匹配当前模型的权重张量，请核对参数名称、形状与权重路径：{sources}')
    used = set(owners.values())
    if backend in ('psf_lite', 'psf_corr', 'psf_dpt') and used == {'initialization'}:
        raise ValueError(f'checkpoint contains no compatible {backend} predictor weights')
    if used == {'initialization'} and 'depth_backend' in details.get('checkpoint', {}).get('config_differences', ()):
        raise ValueError(f'checkpoint belongs to another depth_backend; set {weights_key} for {backend}')
    counts = _parameter_counts(net, loaded_keys)
    print(f"[weights] 全模型去重后加载参数 {counts['loaded_numel']:,}/{counts['total_numel']:,} (numel)，"
          f"保留初始参数 {counts['skipped_numel']:,}", flush=True)
    return {priority_key: priority, 'strict_weight_load': strict, 'sources': sources, 'details': details, **counts,
            f'{backend}_tensor_sources': owners, f'final_{backend}_source': next(iter(used)) if len(used) == 1 else 'mixed'}


class InverseDepthCalibration(nn.Module):
    """Shared positive inverse-depth mapping, fitted only on training labels."""
    def __init__(self):
        super().__init__()
        self.raw_gain = nn.Parameter(torch.tensor(-3.))
        self.bias = nn.Parameter(torch.tensor(-1.5))

    def forward(self, relative):
        inverse_m = F.softplus(F.softplus(self.raw_gain) * relative.float() + self.bias)
        return (inverse_m + 1e-6).reciprocal()


class DepthModel(nn.Module):
    def __init__(self, c, load_pretrained=True):
        super().__init__()
        self.backend = c.get('depth_backend', 'da')
        self.calibration = None
        if not 0 < c['depth_min'] < c['depth_max']:
            raise ValueError('Check metric depth range and depth unit')
        if self.backend == 'da':
            from depth_anything_v2.dpt import DepthAnythingV2

            features, channels = SPECS[c['encoder']]
            model_type = c.get('da_model_type', 'metric')
            if model_type not in ('metric', 'relative'):
                raise ValueError("da_model_type must be 'metric' or 'relative'")
            maximum = c['metric_max_depth'] if model_type == 'metric' else None
            if maximum is not None and c['depth_max'] > maximum:
                raise ValueError('Check metric depth range and depth unit')
            self.da = DepthAnythingV2(encoder=c['encoder'], features=features,
                                      out_channels=channels, max_depth=maximum)
            if model_type == 'relative':
                self.calibration = InverseDepthCalibration()
            configure_attention(self.da, c['attention_backend'])
        elif self.backend == 'yolo':
            self.yolo = _yolo_adapter().build_yolo(c['yolo_size'])
        elif self.backend == 'psf_lite':
            from psf_lite import PSFLite
            self.psf_lite = PSFLite(c.get('psf_lite_width', 16), c.get('psf_lite_contrast_gain', 0.))
        elif self.backend == 'psf_corr':
            from psf_corr import PSFCorr
            self.psf_corr = PSFCorr(c)
        elif self.backend == 'psf_dpt':
            from psf_dpt import PSFDPT
            self.psf_dpt = PSFDPT(c)
        else:
            raise ValueError("depth_backend must be 'da', 'yolo', 'psf_lite', 'psf_corr' or 'psf_dpt'")
        memory_key = f'checkpoint_{self.backend}_activations'
        mode = c.get(memory_key, False)
        if mode != 'auto' and type(mode) is not bool:
            raise ValueError(f"{memory_key} must be 'auto', True or False")
        self.checkpoint_activations = not tiled(c) if mode == 'auto' else mode
        self.phase_refine_rows = c.get('phase_refine_rows', 0)
        self.grid_xy = tuple(c.get('phase_grid_xy', (4, 2)))
        self.register_buffer('_base_grid', None, persistent=False)
        self.register_buffer('_base_linear', None, persistent=False)
        self._grid_key = None
        self.mask_seed = c['phase_mask_seed']
        if type(self.mask_seed) is not int or self.mask_seed < 0:
            raise ValueError('phase_mask_seed must be a nonnegative integer')
        self.mask_mode = c['phase_mask_mode']
        if self.mask_mode not in ('regular', 'fixed', 'learned'):
            raise ValueError("phase_mask_mode must be 'regular', 'fixed' or 'learned'")
        self.mask = (LearnedMask(self.grid_xy, c['mask_tile_hw'], self.mask_seed)
                     if self.mask_mode == 'learned' else None)
        if self.mask is not None and c.get('lr_mask') == 0:
            # Do not let a disabled surrogate gradient affect joint gradient clipping.
            self.mask.requires_grad_(False)
        self.coord_embed = None
        if c['use_coordinate_prior']:
            if self.backend == 'da':
                self.coord_embed = nn.Conv2d(2, self.da.pretrained.embed_dim, 14, stride=14, bias=False)
            elif self.backend == 'psf_lite':
                self.coord_embed = nn.Conv2d(2, c.get('psf_lite_width', 16), 1, bias=False)
            elif self.backend == 'psf_corr':
                self.coord_embed = nn.Conv2d(2, 2*c.get('psf_corr_width', 16), 1, bias=False)
            elif self.backend == 'psf_dpt':
                self.coord_embed = nn.Conv2d(2, 2*c.get('psf_dpt_width', 32), 1, bias=False)
            else:
                self.coord_embed = nn.Conv2d(2, 3, 1, bias=False)
            nn.init.zeros_(self.coord_embed.weight)
        self.refiner = FrameRefiner('measurement') if c['use_refiner'] else None
        self.phase_fusion = None
        if c.get('phase_arch') == 'fusion':
            from phase_fusion import PhaseFusion, validate_fusion
            validate_fusion(c)
            self.phase_fusion = PhaseFusion(c, self.da.depth_head.scratch.output_conv1.out_channels)
        self.freeze_depth = c.get(f'freeze_{self.backend}', False)
        self.freeze_encoder = c['freeze_encoder']
        getattr(self, self.backend).requires_grad_(not self.freeze_depth)
        encoder, _ = self.encoder_decoder()
        encoder.requires_grad_(not (self.freeze_encoder or self.freeze_depth))

        self.weight_load = load_training_weights(self, c) if load_pretrained else None
        self.train()

    def encoder_decoder(self):
        if self.backend == 'da':
            return self.da.pretrained, self.da.depth_head
        if self.backend in ('psf_lite', 'psf_corr', 'psf_dpt'):
            predictor = getattr(self, self.backend)
            return predictor.encoder, predictor.decoder
        split = len(self.yolo.yaml['backbone'])
        return self.yolo.model[:split], self.yolo.model[split:]

    def train(self, mode=True):
        super().train(mode)
        if mode:
            if self.freeze_depth:
                getattr(self, self.backend).eval()
            elif self.freeze_encoder:
                self.encoder_decoder()[0].eval()
            if self.backend == 'yolo':
                # Small phase groups share a scene. Keep pretrained running
                # statistics stable, including when backward recomputes a group.
                for layer in self.yolo.modules():
                    if isinstance(layer, nn.BatchNorm2d):
                        layer.eval()
        return self

    def predict_parts(self, parts, coords, hw, *, overview=False, return_aux=False,
                      with_features=False, sensor_origin_yx=(0, 0)):
        h, w = parts.shape[-2:]
        xy = None
        if self.coord_embed is not None:
            scale = parts.new_tensor([max(hw[0]-1, 1), max(hw[1]-1, 1)])
            physical = coords.float()
            if tuple(sensor_origin_yx) != (0, 0):
                physical = physical + physical.new_tensor(sensor_origin_yx)
            xy = (2 * physical / scale - 1).masked_fill(coords < 0, 0)
            xy = xy.permute(0, 3, 1, 2)
        if self.backend == 'yolo':
            return _yolo_adapter().predict_yolo(
                self.yolo, parts, self.coord_embed(xy) if xy is not None else None)
        if self.backend == 'psf_lite':
            position = None if xy is None else self.coord_embed(F.avg_pool2d(xy, 2, ceil_mode=True))
            return self.psf_lite(parts, position)
        if self.backend in ('psf_corr', 'psf_dpt'):
            position = None if xy is None else self.coord_embed(F.avg_pool2d(xy, 4, ceil_mode=True))
            return getattr(self, self.backend)(parts, position, overview=overview, return_aux=return_aux)
        pad = (0, -w % 14, 0, -h % 14)
        x = model_input(F.pad(parts, pad))
        tokens = None if xy is None else self.coord_embed(F.pad(xy, pad)).flatten(2).transpose(1, 2)
        if with_features:
            depth, dense = self.da(x, coord_tokens=tokens, return_features=True)
            value = depth[:, :h, :w].float()
            if self.calibration is not None:
                value = self.calibration(value)
            return value, self.phase_fusion.project(dense, x.shape[-2:], (h, w))
        depth = self.da(x, coord_tokens=tokens)[:, :h, :w].float()
        return self.calibration(depth) if self.calibration is not None else depth

    def _predict_all_parts(self, parts, coords, hw, chunk):
        preds = []
        for y, pos in zip(parts.split(chunk), coords.split(chunk)):
            if self.checkpoint_activations and self.training and torch.is_grad_enabled():
                depth = checkpoint(self.predict_parts, y, pos, hw, use_reentrant=False)
            else:
                depth = self.predict_parts(y, pos, hw)
            preds.append(depth)
        return torch.cat(preds)

    def forward_global(self, overview, frame_hw, origin_yx, sensor_hw):
        """Run the shared network once on the complete ROI, without the native-pitch refiner."""
        coords = None
        if self.coord_embed is not None:
            coords = sensor_coordinates(overview.shape, frame_hw, origin_yx, overview.device)
        options = {'overview': True} if self.backend in ('psf_corr', 'psf_dpt') else {}
        if self.checkpoint_activations and self.training and torch.is_grad_enabled():
            return checkpoint(self.predict_parts, overview[None], coords, sensor_hw, use_reentrant=False, **options)[0]
        return self.predict_parts(overview[None], coords, sensor_hw, **options)[0]

    def forward_tiles(self, parts, origins_yx, sensor_hw, *, return_aux=False):
        """One batch of contiguous windows. Coordinates refer to physical sensor pixels."""
        if parts.ndim != 3 or len(origins_yx) != len(parts):
            raise ValueError('forward_tiles expects [B,H,W] and one sensor origin per window')
        _, h, w = parts.shape
        sh, sw = sensor_hw
        if any(y < 0 or x < 0 or y+h > sh or x+w > sw for y, x in origins_yx):
            raise ValueError(f'Window {(h,w)} at {origins_yx} outside sensor_hw={sensor_hw}')
        coords = None
        if self.coord_embed is not None:
            # Build coordinates only for this batch, never a full [H,W,2] sensor grid.
            start = torch.as_tensor(origins_yx, device=parts.device, dtype=torch.float32)
            y = torch.arange(h, device=parts.device)[None, :, None] + start[:, 0, None, None]
            x = torch.arange(w, device=parts.device)[None, None, :] + start[:, 1, None, None]
            coords = torch.stack(torch.broadcast_tensors(y, x), dim=-1)
        if return_aux and self.backend not in ('psf_corr', 'psf_dpt'):
            raise ValueError("return_aux requires depth_backend='psf_corr' or 'psf_dpt'")
        options = {'return_aux': True} if return_aux else {}
        if self.checkpoint_activations and self.training and torch.is_grad_enabled():
            depth = checkpoint(self.predict_parts, parts, coords, sensor_hw, use_reentrant=False, **options)
        else:
            depth = self.predict_parts(parts, coords, sensor_hw, **options)
        if self.refiner is not None:
            delta = self.refiner(torch.stack((depth, parts), dim=1))
            depth = depth + delta[:, 0].float()
        return depth

    def _base_coords(self, hw, device):
        key = (tuple(hw), self.mask_seed, self.grid_xy, self.mask_mode)
        device = torch.device(device)
        if self._grid_key != key or self._base_grid.device != device:
            coords = fixed_coords(hw, self.mask_seed, self.grid_xy, persist=self.mask_mode == 'fixed',
                                  regular=self.mask_mode == 'regular')
            self._base_grid = torch.from_numpy(coords).to(device)
            y, x = self._base_grid.unbind(-1)
            linear = y.long().mul_(hw[1]).add_(x).reshape(-1)
            pixels = hw[0] * hw[1]
            if linear.numel() > pixels:
                # Route each empty slot to its own zero after the real pixels.
                # The padded grid is now a permutation, including at the edges.
                linear.masked_scatter_(linear < 0, torch.arange(pixels, linear.numel(), device=device))
            self._base_linear = linear
            self._grid_key = key
        return self._base_grid

    def sampling_coords(self, hw, device):
        base = self._base_coords(hw, device)
        return self.mask.route(base) if self.mask is not None else base

    def _fusion_frame(self, frame, chunk, coords, origin, sensor):
        from phase_fusion import check_origin
        check_origin(frame.shape, origin, sensor)
        linear = self._base_linear
        flat = frame.reshape(-1)
        if linear.numel() > flat.numel():
            flat = F.pad(flat, (0, linear.numel()-flat.numel()))
        parts = flat.index_select(0, linear).view(coords.shape[:-1])
        depths, maps = [], []
        options = dict(with_features=True, sensor_origin_yx=origin)
        for y, pos in zip(parts.split(chunk), coords.split(chunk)):
            if self.checkpoint_activations and self.training and torch.is_grad_enabled():
                d, f = checkpoint(self.predict_parts, y, pos, sensor, use_reentrant=False, **options)
            else:
                d, f = self.predict_parts(y, pos, sensor, **options)
            depths.append(d)
            maps.append(f)
        # linear is a bijection even for padded slots. Discard those slots only AFTER scatter.
        z = torch.cat(depths).reshape(-1)
        depth = z.new_empty(z.shape).scatter_(0, linear, z)[:frame.numel()].view_as(frame)
        channels = self.phase_fusion.features
        f = torch.cat(maps).view(-1, channels)
        positions = linear[:, None].expand(-1, channels)
        restored = f.new_empty(f.shape).scatter_(0, positions, f)[:frame.numel()]
        del maps, f, depths, z
        result = self.phase_fusion(depth, frame, restored.view(*frame.shape, channels),
                                   origin, sensor, self.phase_refine_rows, self.checkpoint_activations)
        return result, depth

    def forward_frame(self, frame, chunk=1, return_coords=False, *, sensor_origin_yx=(0, 0),
                      sensor_hw=None, return_aux=False):
        if frame.ndim != 2 or type(chunk) is not int or chunk < 1:
            raise ValueError('phase requires a single [H,W] frame and positive integer subimage batch size')
        hw = frame.shape
        base = self._base_coords(hw, frame.device)
        if self.phase_fusion is not None:
            if return_aux and return_coords:
                raise ValueError('Request phase auxiliary depth or sampling coordinates separately')
            result, coarse = self._fusion_frame(frame, chunk, base, sensor_origin_yx,
                                                hw if sensor_hw is None else sensor_hw)
            if return_aux:
                return result, coarse
            return (result, base) if return_coords else result
        if return_aux:
            raise ValueError("return_aux in forward_frame requires phase_arch='fusion'")
        # Training differentiates both the split and its inverse. Deployment needs
        # only the final integer coordinates: a single gather and inverse scatter.
        train_mask = (self.mask is not None and self.training and torch.is_grad_enabled()
                      and any(p.requires_grad for p in self.mask.parameters()))
        need_routed_coords = not train_mask or return_coords or self.coord_embed is not None
        coords = self.mask.route(base) if self.mask is not None and need_routed_coords else base
        scatter_coords = base if train_mask else coords
        linear = self._base_linear if scatter_coords is base else None
        if linear is None:
            rows, cols = scatter_coords.unbind(-1)
            parts = frame[rows.clamp_min(0).long(), cols.clamp_min(0).long()].masked_fill(rows < 0, 0)
        else:
            flat = frame.reshape(-1)
            if linear.numel() > flat.numel():
                flat = F.pad(flat, (0, linear.numel() - flat.numel()))
            parts = flat.index_select(0, linear).reshape(base.shape[:-1])
        if train_mask:
            parts = self.mask.route(parts)
        preds = self._predict_all_parts(parts, coords, hw, chunk)
        if train_mask:
            preds = self.mask.route(preds, inverse=True)
        if linear is None:
            coarse = restore(preds, scatter_coords, hw)
        else:
            # This permutation covers every destination exactly once.
            restored = preds.new_empty(linear.numel()).scatter_(0, linear, preds.reshape(-1))
            coarse = restored[:frame.numel()].reshape(hw)
        final = self._refine(coarse, frame)
        return (final, coords) if return_coords else final

    def forward(self, parts, coords, hw, chunk=1):
        """Compatibility with prepared, fixed partitions."""
        if self.phase_fusion is not None:
            raise ValueError("phase_arch='fusion' requires forward_frame on a raw measurement")
        if self.mask is not None:
            raise ValueError('Learnable masks require forward_frame on the raw image')
        pred = self._predict_all_parts(parts, coords, hw, chunk)
        coarse = restore(pred, coords, hw)
        if self.refiner is None:
            return coarse
        return self._refine(coarse, restore(parts, coords, hw))

    def _refine(self, coarse, y):
        if self.refiner is None:
            return coarse
        def refine(z, measurement):
            residual = self.refiner(torch.stack((z, measurement))[None])
            return z + residual[0, 0].float()

        rows = self.phase_refine_rows
        if not rows or rows >= coarse.shape[0]:
            return refine(coarse, y)
        # Three same-size 3x3 convolutions. Discard the halo on the inner ends
        # only, so even across strip boundaries each output sees its true neighbors.
        halo = self.refiner.radius
        strips = []
        for start in range(0, coarse.shape[0], rows):
            end = min(start+rows, coarse.shape[0])
            top = max(0, start-halo)
            inputs = coarse[top:end+halo], y[top:end+halo]
            if self.checkpoint_activations and self.training and torch.is_grad_enabled():
                result = checkpoint(refine, *inputs, use_reentrant=False)
            else:
                result = refine(*inputs)
            strips.append(result[start-top:end-top])
        return torch.cat(strips, dim=0)
