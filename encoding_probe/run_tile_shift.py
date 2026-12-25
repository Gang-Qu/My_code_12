"""Frozen tile-grid experiments. Edit SHIFT here, then run in a fresh process."""
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import sys

import numpy as np
import tifffile
import torch

ROOT = Path(__file__).resolve().parents[1]
if "data" in sys.modules and Path(getattr(sys.modules["data"], "__file__", "") or "").resolve() != ROOT/"data.py":
    raise ImportError("Run the My_code_12 probe in a fresh process. Another data.py is already loaded.")
sys.path.insert(0, str(ROOT))
from data import measurement, center_region, apply_sensor_crop, image_files, configured_extensions
from settings import SETTINGS
if __package__:
    from .seam_stats import plane_stats, shift_stats, seam_lines
    from .shift_grid import load_tiles
else:
    from seam_stats import plane_stats, shift_stats, seam_lines
    from shift_grid import load_tiles


SHIFT = dict(
    # 只测实拍或已有 TIFF 时，将 plane_manifest 设为 ""，再填写 measurement_path。
    plane_manifest=r"D:\dh_probe\planes\planes_YYYYMMDD_HHMMSS_ffffff\manifest.json",
    measurement_path="",    # 单个 TIFF 或仅含测量值的文件夹。也可直接选旧实验的 normal.tif、swap.tif
    checkpoints={"tiles": r"D:\reconstruction\tiles\epoch_020.pt"},  # My_code_12 完整 tiles 权重
    output_root=r"D:\dh_probe\shift_results",
    shifts_yx=["half"],     # 原网格会自动运行。DA 可填 [(224,0),(0,336),(224,336)]，PSF-DPT 建议 [(224,320)]
    band_px=12,             # 评测接缝半宽。额外报告剔除固定边缘窗口的内区
    inference_batch_size=1, inference_precision="float32", device="auto",
    # 以下三项默认重放权重中的设置。单独测试偏置校正时另跑一次并改成 0.5。
    tile_bias_strength=None, tile_bias_limit_m=None, inference_global_depth=None,
    # 以下设置仅用于 measurement_path。全幅图传感器原点不必填写，裁剪图填写一基 x,y。
    sensor_hw=(3672, 5496), real_origin_xy=None, center_crop_hw=None,
    real_camera_profile="", real_black_dn=None, real_dn_per_unit=None, real_white_dn=65504.,
    repair_hot_pixels=True, input_encoding="linear", black_level=0., white_level=None, gain=1.,
    known_planes_m={},      # 可选 {"plate.tif": 2.0}。仅当整幅有效区域均为已知距离平面才填写
    save_predictions=False, # True 额外保存每个布局的全分辨率 float32 米制深度
    save_previews=True, preview_max_side=768, error_display_m=.5,
)


def dump(path, value):
    def encode(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(f"Unexpected non-JSON value {type(x).__name__}")
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                               default=encode), encoding="utf-8")


def table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def frames(cfg):
    """Replay exactly one measurement at a time. Depth is a scalar for scoring only."""
    cfg = {**SHIFT, **cfg}
    if cfg["plane_manifest"]:
        path = Path(cfg["plane_manifest"]).expanduser()
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        if manifest.get("format") != "dh-planes-v1" or not manifest.get("groups"):
            raise ValueError(f"{path}: use the manifest from run_planes.py. "
                             "For older probes select a measurement TIFF via measurement_path.")
        seen = {}
        for group in manifest["groups"]:
            name = group["id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError(f"Unexpected group id {name!r}")
            folder = path.parent / name
            frame = tifffile.imread(folder/"measurement.tif")
            valid = tifffile.imread(folder/"valid.tif") != 0
            if (frame.dtype != np.float32 or frame.shape != tuple(group["hw"]) or frame.ndim != 2
                    or frame.shape != valid.shape or int(valid.sum()) != group["valid_pixels"]):
                raise ValueError(f"{folder}: check float32 measurement, mask and manifest dimensions")
            key = group["texture"]
            if key in seen and seen[key] != group["texture_sha256"]:
                raise ValueError(f"{folder}: texture {key} changed across controls")
            seen[key] = group["texture_sha256"]
            yield (name, group["kind"], group["texture"], float(group["depth_m"]),
                   frame, valid, group["origin_yx"], manifest["sensor_hw"], str(folder/"measurement.tif"))
            del frame, valid
    if cfg["measurement_path"]:
        src = Path(cfg["measurement_path"]).expanduser()
        paths = (image_files(src, extensions=configured_extensions(SETTINGS, "real_image_extensions"))
                 if src.is_dir() else [src])
        for i, path in enumerate(paths):
            meta = {}
            y, valid = measurement(path, cfg, real=True, sensor_meta=meta)
            region, info = center_region(y.shape, y.shape, cfg)
            apply_sensor_crop(info, meta)
            truth = cfg["known_planes_m"].get(path.name)
            yield (f"input_{i:04d}", "input", path.name, truth,
                   np.ascontiguousarray(y[region]), np.ascontiguousarray(valid[region]),
                   info["sensor_origin_yx"], info["sensor_hw"], str(path))
            del y, valid


def masks(valid, plan, moved):
    yield "all", valid
    # Fixed first/last windows can dilute the effect of moving the interior grid.
    h, w = valid.shape
    dy, dx = (a if plan[k] != moved[k] else 0 for a, k in zip(plan["tile_hw"], ("starts_y","starts_x")))
    if (dy or dx) and 2*dy < h and 2*dx < w:
        interior = np.zeros_like(valid)
        interior[dy:h-dy, dx:w-dx] = valid[dy:h-dy, dx:w-dx]
        if interior.any():
            yield "inner", interior


def layout_record(meta, pred, valid, plan, diag, layout):
    obs = diag["tile_consistency"]["all"]
    fit = diag["tile_consistency"].get("bias_fit", {})
    return dict(**meta, layout=layout, tile_rows=plan["grid_hw"][0], tile_cols=plan["grid_hw"][1],
                **plane_stats(pred, valid, meta["depth_m"]),
                overlap_mae_m=obs["local"]["overlap_mae_m"],
                pair_bias_m=obs["local"]["mean_abs_pair_bias_m"],
                global_overlap_mae_m=obs["corrected"]["overlap_mae_m"],
                bias_median_after_m=fit.get("mean_abs_median_after_m"))


def plane_response(layouts):
    """Mean depth change for adjacent same-texture planes; never pair unrelated real scenes."""
    groups = {}
    for row in layouts:
        if row["experiment"] == "input":
            continue
        key = tuple(row[k] for k in ("model", "experiment", "texture", "layout"))
        groups.setdefault(key, []).append(row)
    result = []
    for (model, kind, texture, layout), rows in groups.items():
        rows.sort(key=lambda row: row["depth_m"])
        for a, b in zip(rows, rows[1:]):
            span = b["depth_m"] - a["depth_m"]
            if span <= 0:
                raise ValueError("Duplicate plane in manifest. Generate a unique depth list.")
            move = b["mean_m"] - a["mean_m"]
            result.append(dict(model=model, experiment=kind, texture=texture, layout=layout,
                               near_m=a["depth_m"], far_m=b["depth_m"], expected_delta_m=span,
                               predicted_delta_m=move, depth_response=move/span,
                               near_std_m=a["std_m"], far_std_m=b["std_m"]))
    return result


def preview(path, meta, baseline, changed, valid, plans, stats, bounds, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    h, w = valid.shape
    ratio = min(1., cfg["preview_max_side"]/max(h,w))
    size = (max(1, round(w*ratio)), max(1, round(h*ratio)))
    def small(a):
        return np.asarray(Image.fromarray(a).resize(size, Image.Resampling.BILINEAR))
    p, q = small(baseline), small(changed)
    visible = small(valid.astype(np.float32)) >= .5
    ref = meta["depth_m"]
    if ref is None:
        ref = float(np.mean(baseline, where=valid, dtype=np.float64))
        residual = "vs original mean (no GT)"
    else:
        residual = f"error vs {ref:g} m plane"
    limit = cfg["error_display_m"]
    extent = (-.5, w-.5, h-.5, -.5)
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 7.8), layout="constrained")
    for j, (image, title) in enumerate(((p, "Original grid"), (q, "Moved grid"))):
        m = axs[0,j].imshow(image, cmap="turbo", vmin=bounds[0], vmax=bounds[1], extent=extent)
        axs[0,j].set_title(title + " | depth (m)")
        axs[1,j].imshow(np.where(visible, image-ref, np.nan), cmap="coolwarm", vmin=-limit,
                        vmax=limit, extent=extent)
        axs[1,j].set_title(title + " | " + residual)
    diff = axs[0,2].imshow(np.where(visible, q-p, np.nan), cmap="coolwarm",
                            vmin=-limit, vmax=limit, extent=extent)
    axs[0,2].set_title("Moved minus original (m)")
    axs[1,2].imshow(visible, cmap="gray", vmin=0, vmax=1, extent=extent)
    for plan, color, style in zip(plans, ("#1265bf", "#da5210"), ("-", "--")):
        rows, cols = seam_lines(plan)
        for y in rows:
            axs[1,2].axhline(y, color=color, linestyle=style, lw=1.)
        for x in cols:
            axs[1,2].axvline(x, color=color, linestyle=style, lw=1.)
    axs[1,2].set_title("Scored area (white) | blue: original, orange: moved")
    for ax in axs.flat:
        ax.set_axis_off()
    fig.colorbar(m, ax=axs[0,:2], label="Depth (m)", shrink=.8)
    fig.colorbar(diff, ax=axs[:,2], label="Signed difference (m)", shrink=.75)
    fig.suptitle(f"{meta['model']}   {meta['group']}   {path.stem}     "
                 f"mean |shift| = {stats['shift_mae_m']:.4f} m     P95 = {stats['shift_p95_m']:.4f} m")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def score_frame(case, model, predict, config, dest, cfg):
    name, kind, texture, truth, y, valid, origin, sensor, source = case
    if not valid.any() or not np.isfinite(y).all():
        raise ValueError(f"{source}: measurement nonfinite or no usable pixels")
    bounds = config["depth_min"], config["depth_max"]
    if truth is not None and not bounds[0]-1e-6 <= truth <= bounds[1]+1e-6:
        raise ValueError(f"{source}: plane {truth} m outside checkpoint range {bounds}")
    root = dest / name
    root.mkdir()
    meta = dict(model=model, group=name, experiment=kind, texture=texture, depth_m=truth)
    dump(root/"input.json", dict(**meta, source=source, sensor_hw=sensor, origin_yx=origin,
                                 hw=y.shape, valid_pixels=int(valid.sum())))
    layouts, changes = [], []
    seen = set()
    for j, shift in enumerate([(0, 0), *cfg["shifts_yx"]]):
        print(f"[{model}] {name}  {j+1}/{1+len(cfg['shifts_yx'])}  shift={shift}", flush=True)
        pred, plan, diag = predict(y, origin, sensor, shift)
        key = tuple(plan["starts_y"]), tuple(plan["starts_x"])
        if key in seen:
            raise ValueError(f"{name}: shift={shift} duplicates a previous layout. Check shifts_yx and input size.")
        seen.add(key)
        sy, sx = plan["shift_yx"]
        label = f"dy{sy}_dx{sx}"
        dump(root/(label+".json"), dict(plan=plan, diagnostics=diag))
        if cfg["save_predictions"]:
            tifffile.imwrite(root/(label+"_m.tif"), pred, photometric="minisblack", metadata=None)
        layouts.append(layout_record(meta, pred, valid, plan, diag, label))
        if j == 0:
            original, original_plan = pred, plan
            continue
        for region, mask in masks(valid, original_plan, plan):
            s = shift_stats(original, pred, mask, original_plan, plan, band_px=cfg["band_px"])
            changes.append(dict(**meta, layout=label, region=region, **s))
            if region == "all":
                print(f"  mean |shift|={s['shift_mae_m']:.4f} m  P95={s['shift_p95_m']:.4f} m", flush=True)
                if cfg["save_previews"]:
                    preview(root/(label+".png"), meta, original, pred, valid,
                            (original_plan, plan), s, bounds, cfg)
        del pred
    return layouts, changes


def run(settings):
    c = {**SHIFT, **settings}
    if not (c["measurement_path"] or c["plane_manifest"]):
        raise ValueError("Provide plane_manifest and/or measurement_path")
    if not c["checkpoints"]:
        raise ValueError("Set at least one full My_code_12 tiles checkpoint")
    if not isinstance(c["shifts_yx"], (tuple, list)) or not c["shifts_yx"]:
        raise ValueError("shifts_yx must be a list such as ['half'] or [(224,0),(0,336)]")
    if (type(c["band_px"]) is not int or c["band_px"] < 1 or not np.isfinite(c["error_display_m"])
            or c["error_display_m"] <= 0 or type(c["preview_max_side"]) is not int or c["preview_max_side"] < 1):
        raise ValueError("Check band_px, preview_max_side and error_display_m, all must be positive")
    device = c["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(c["output_root"]).expanduser() / datetime.now().strftime("shift_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    dump(out/"settings.json", c)
    layouts, shifts = [], []
    for name, path in c["checkpoints"].items():
        if not re.fullmatch(r"[\w-]+", name):
            raise ValueError(f"Choose a plain model name: {name!r}")
        dest = out/name
        dest.mkdir()
        predict, config = load_tiles(path, device, c, dest/"weight_load.json")
        keys = ("depth_backend", "encoder", "tile_hw", "overlap_hw", "depth_min", "depth_max",
                "use_coordinate_prior", "use_global_depth", "global_blend", "global_grid_hw",
                "tile_bias_strength", "tile_bias_limit_m", "inference_batch_size", "inference_precision")
        dump(dest/"effective.json", {k: config.get(k) for k in keys})
        for frame in frames(c):
            ll, ss = score_frame(frame, name, predict, config, dest, c)
            layouts.extend(ll)
            shifts.extend(ss)
            table(out/"per_layout.csv", layouts)
            table(out/"grid_shift.csv", shifts)
            del frame
        del predict
    response = plane_response(layouts)
    table(out/"plane_response.csv", response)
    dump(out/"summary.json", dict(per_layout=layouts, grid_shift=shifts, plane_response=response))
    print(f"[ready] {out}", flush=True)
    return out


if __name__ == "__main__":
    run(SHIFT)
