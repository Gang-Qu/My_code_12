"""Frozen whole-ROI DA context in the native My_code_12 coordinate convention."""
from hashlib import sha256
from pathlib import Path
import sys

import torch

_PARENT = Path(__file__).resolve().parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from global_depth import area_reduce, global_hw
from model import DepthModel, load_matching_tensors
from phase_fusion import check_origin
from settings import SETTINGS, tiled


def _fingerprint(path):
    digest = sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _load(cfg):
    trained = bool(cfg.get('da_checkpoint'))
    if not trained and cfg.get('da_model_type', 'metric') != 'metric':
        raise ValueError('Official relative DA weights have no metric calibration. Use da_checkpoint '
                         'from a My_code_12 DA run with trained calibration, or supply metric da_weights.')
    key = 'da_checkpoint' if trained else 'da_weights'
    if not cfg.get(key) or not Path(cfg[key]).expanduser().is_file():
        raise FileNotFoundError(f'{key}={cfg.get(key)!r}: set a local My_code_12 DA checkpoint '
                                'or leave da_checkpoint empty and set a local official metric da_weights')
    path = Path(cfg[key]).expanduser()
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(ck, dict):
        raise ValueError(f'{key}={path} must contain a PyTorch state dictionary')
    if trained:
        if not isinstance(ck.get('config'), dict) or 'model' not in ck:
            raise ValueError(f'da_checkpoint={path} needs model and config from My_code_12. '
                             'Use da_weights for an official metric state dictionary.')
        config = ck['config']
        if config.get('depth_backend', 'da') != 'da':
            raise ValueError(f"da_checkpoint={path} has depth_backend={config['depth_backend']!r}, expected 'da'")
        state = ck['model']
    else:
        if 'config' in ck and 'model' in ck:
            raise ValueError(f'{path} is a training checkpoint. Set da_checkpoint instead of da_weights.')
        if path.stem == 'depth_anything_v2_' + cfg['encoder']:
            raise ValueError(f'{path} has the official relative DA filename. Use metric weights or '
                             'a calibrated My_code_12 da_checkpoint.')
        # Official weights have neither sensor embeddings nor a phase/tile restoration head.
        config = dict(cfg, depth_backend='da', use_coordinate_prior=False, use_refiner=False,
                      spatial_mode='tiles', phase_arch='legacy', phase_mask_mode='regular')
        state = ck.get('state_dict', ck)
    with torch.random.fork_rng(devices=[]):
        net = DepthModel(config, load_pretrained=False)
    load_matching_tensors(net if trained else net.da, state, strict=True, source=f'{key}={path}')
    return net, config, key, path


class Overview:
    """One DA pass per ROI. Only the overview prior and its aligned DPT map are used."""
    def __init__(self, cfg, device):
        cfg = {**SETTINGS, **cfg}
        self.max_side = cfg['global_max_side']
        if type(self.max_side) is not int or self.max_side < 14:
            raise ValueError('global_max_side must be an integer >=14 for DA')
        net, config, key, path = _load(cfg)
        self.net = net.requires_grad_(False).eval().to(device)
        self.feature_channels = net.da.depth_head.scratch.output_conv2[0].in_channels
        # Legacy phase checkpoints learned coordinates relative to the frame, unlike tiles/fusion.
        self.local = (net.coord_embed is not None and not tiled(config)
                      and config.get('phase_arch', 'legacy') == 'legacy')
        coords = 'none' if net.coord_embed is None else ('frame' if self.local else 'sensor')
        self.signature = dict(version=1, source=key, sha256=_fingerprint(path),
                              encoder=config['encoder'], channels=self.feature_channels,
                              da_model_type=config.get('da_model_type', 'metric'),
                              metric_max_depth=net.da.max_depth, coordinates=coords,
                              max_side=self.max_side, attention=config['attention_backend'])
        print(f'[overview] {config["encoder"]} {self.signature["da_model_type"]}, '
              f'coordinates={coords}, max_side={self.max_side}, DPT channels={self.feature_channels}. '
              'Frozen full-ROI DA, no tiling, phase sampling or native refiner.', flush=True)

    @torch.no_grad()
    def __call__(self, y, origin_yx, sensor_hw, return_features=False):
        if y.ndim != 4 or y.shape[:2] != (1, 1) or min(y.shape[-2:]) < 1 or not y.is_floating_point():
            raise ValueError('Overview requires one linear floating point measurement [1,1,H,W]')
        frame_hw = tuple(y.shape[-2:])
        check_origin(frame_hw, origin_yx, sensor_hw)
        if self.local:
            origin_yx, sensor_hw = (0, 0), frame_hw
        h, w = global_hw(frame_hw, self.max_side)
        features = []
        hook = None
        if return_features:
            # The pre-hook captures DPT just after its own 8-to-14 interpolation.
            # Reuse forward_global for ImageNet normalization, coordinates, DA padding
            # and metric conversion, including any calibrated inverse-depth layer.
            def capture(module, inputs):
                features.append(inputs[0][..., :h, :w].contiguous())
            hook = self.net.da.depth_head.scratch.output_conv2.register_forward_pre_hook(capture)
        try:
            with torch.autocast(device_type=y.device.type, enabled=False):
                coarse = area_reduce(y[0, 0], (h, w))
                z = self.net.forward_global(coarse, frame_hw, origin_yx, sensor_hw)[None, None].float()
        finally:
            if hook is not None:
                hook.remove()
        if not torch.isfinite(z).all():
            raise FloatingPointError('Nonfinite DA global depth, check measurement radiometry and weights')
        if return_features:
            if len(features) != 1 or features[0].shape != (1, self.feature_channels, h, w):
                raise RuntimeError('Unexpected DA decoder feature dimensions')
            return z, features[0].float()
        return z
