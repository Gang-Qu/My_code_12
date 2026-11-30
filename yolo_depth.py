"""Ultralytics YOLO26-Depth adapter for phase-sampled measurement tensors."""
import torch.nn.functional as F


def build_yolo(size):
    if size not in ('n', 's'):
        raise ValueError("yolo_size must be 'n' or 's'")
    try:
        from ultralytics.nn.tasks import DepthModel
    except ImportError as exc:
        raise ImportError('YOLO26-Depth requires: python -m pip install -r requirements-yolo.txt') from exc
    # Construct from the installed YAML so our own checkpoints replay offline.
    return DepthModel(f'yolo26{size}-depth.yaml', ch=3, verbose=False)


def official_state(path, size):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DepthModel

    source = YOLO(path).model.float()
    if not isinstance(source, DepthModel):
        raise ValueError(f'{path}: expected an Ultralytics YOLO26 depth checkpoint')
    if source.yaml.get('scale') != size:
        raise ValueError(f"{path}: weight scale={source.yaml.get('scale')!r}, yolo_size={size!r}")
    state = source.state_dict()
    head = source.model[-1]
    # Released weights can contain a trailing refinement block. The head uses
    # one block per fusion between adjacent pyramid levels (nl - 1 blocks).
    prefix = f'model.{len(source.model) - 1}.refine.'
    unused = tuple(f'{prefix}{i}.' for i in range(head.nl - 1, len(head.refine)))
    ignored = [name for name in state if name.startswith(unused)]
    for name in ignored:
        del state[name]
    return state, ignored


def predict_yolo(core, parts, coordinate_bias):
    h, w = parts.shape[-2:]
    stride = int(core.stride.max())
    rgb = parts[:, None].expand(-1, 3, -1, -1)
    if coordinate_bias is not None:
        rgb = rgb + coordinate_bias
    rgb = F.pad(rgb, (0, -w % stride, 0, -h % stride)).contiguous()
    depth = core(rgb)
    if isinstance(depth, dict):
        # In train mode Ultralytics returns raw depth. Its eval path already
        # applies this checkpoint's log-affine metric calibration.
        head = core.model[-1]
        depth = (head.cal_a * depth['depth'].float().log() + head.cal_b).exp()
    depth = F.interpolate(depth.float(), size=rgb.shape[-2:], mode='bilinear', align_corners=True)
    return depth[:, 0, :h, :w]
