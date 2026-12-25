"""Frozen, native-resolution comparison. Edit EVALUATION here and run this file."""
import csv
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np
import tifffile
import torch

from adapter import load_predictor
from probe_metrics import measure, aggregate

EVALUATION = dict(
    manifest=r"D:\dh_probe\inputs\probe_YYYYMMDD_HHMMSS_ffffff\manifest.json",
    output_root=r"D:\dh_probe\results",
    checkpoints={
        "phase": r"D:\reconstruction\phase\epoch_020.pt",  # My_code_12 完整重建权重
        # "tiles": r"D:\reconstruction\tiles\epoch_020.pt",
        # "fusion": r"D:\reconstruction\fusion\epoch_020.pt",
    },
    device="auto", inference_batch_size=1, inference_precision="float32",
    min_change_m=.10, tie_m=.01,     # 编码至少改变 10 cm，预测改变不超过 1 cm 记未响应
    min_input_change=1e-6,            # 仅作数值相同告警，不代表相机噪声水平
    split_regions=True,               # 传感器中心一半宽高、外围、编码增加和减少
    save_predictions=False,           # True 额外保存原分辨率米制 float32 TIFF
    save_previews=True, preview_width=640,
)


def read_frame(folder, name, shape):
    path = folder / (name+".tif")
    frame = tifffile.imread(path)
    if frame.shape != tuple(shape) or frame.dtype != np.float32:
        raise ValueError(f"{path}: expected float32 {tuple(shape)}, got {frame.dtype} {frame.shape}")
    return frame


def regions(valid, origin, sensor, a, b, split):
    yield "all", valid
    if not split:
        return
    h, w = valid.shape
    y = np.arange(h) + origin[0] + .5
    x = np.arange(w) + origin[1] + .5
    center = ((np.abs(y[:, None] / sensor[0] - .5) < .25) &
              (np.abs(x[None, :] / sensor[1] - .5) < .25))
    yield "center", valid & center
    yield "outer", valid & ~center
    if b is not None:
        yield "farther", valid & (b > a)
        yield "nearer", valid & (b < a)


def public(row):
    return {k: v for k, v in row.items() if not k.startswith("_")}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison(path, title, a, b, za, zb, pa, pb, mask, bounds, row, width):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    lo, hi = bounds
    h, w = mask.shape
    scale = min(1., width / max(w, h))
    size = (max(1, round(w*scale)), max(1, round(h*scale)))
    def small(v):
        # Downsample only for display, after computing all native-resolution metrics.
        return np.asarray(Image.fromarray(v).resize(size, Image.Resampling.BILINEAR))
    def number(v):
        return "--" if v is None else f"{v:.3f}"
    fig, axs = plt.subplots(2, 4, figsize=(15.5, 6.4), layout="constrained")
    for label, image, code, pred, axes in (("A", a, za, pa, axs[0]), ("B", b, zb, pb, axs[1])):
        target = za if code is None else code
        axes[0].imshow(small(image), cmap="gray", vmin=0, vmax=1)
        axes[0].set_title(f"{label}  Linear input [0,1]")
        axes[1].imshow(small(target), cmap="turbo", vmin=lo, vmax=hi)
        axes[1].set_title("Original GT (no code)" if code is None else "Encoded depth (m)")
        depth = axes[2].imshow(small(pred), cmap="turbo", vmin=lo, vmax=hi)
        axes[2].set_title("Prediction (m)")
        if label == "A":
            axes[3].imshow(small(mask.astype(np.float32)), cmap="gray", vmin=0, vmax=1)
            axes[3].set_title("Scored pixels")
        else:
            diff = axes[3].imshow(small(pb-pa), vmin=lo-hi, vmax=hi-lo, cmap="coolwarm")
            axes[3].set_title("Prediction B - A (m)")
        for ax in axes:
            ax.set_axis_off()
    fig.colorbar(depth, ax=axs[:, 1:3], shrink=.8, label="m")
    fig.colorbar(diff, ax=axs[1, 3], shrink=.8, label="m")
    note = "NO INPUT CONTRAST" if row["low_stimulus"] else f"input MAE={row['measurement_mae']:.3g}"
    fig.suptitle(f"{title}    {note}    beta={number(row['beta'])}    direction={number(row['direction_accuracy'])}"
                 f"    B vs original={number(row['mae_b_to_original_m'])} m"
                 f"    B vs code={number(row['mae_b_to_code_m'])} m")
    fig.savefig(path, dpi=115)
    plt.close(fig)


def evaluate_group(predict, group, manifest, root, dest, model_label, c):
    gid = group["id"]
    if not re.fullmatch(r"[0-9]+_[a-z_]+", gid):
        raise ValueError(f"Unexpected experiment id {gid!r}")
    folder = root / gid
    out = dest / gid
    out.mkdir()
    hw, origin, sensor = group["hw"], group["origin_yx"], manifest["sensor_hw"]
    valid = tifffile.imread(folder/"valid.tif") != 0
    if valid.shape != tuple(hw) or valid.sum() != group["valid_pixels"] or not valid.any():
        raise ValueError(f"{gid}: invalid/mismatched score mask")
    def predict_and_save(name, frame):
        preds = predict(frame, origin, sensor)
        if c["save_predictions"]:
            for stage, p in preds.items():
                tifffile.imwrite(out/f"{name}_{stage}_m.tif", p, photometric="minisblack", metadata=None)
        return preds
    a = read_frame(folder, "normal", hw)
    za = read_frame(folder, "normal_m", hw)
    pa = predict_and_save("normal", a)
    rows = []
    for name in group["controls"]:
        if name not in ("reverse", "fixed", "clear", "swap"):
            raise ValueError(f"Unsupported control {name!r}")
        b = read_frame(folder, name, hw)
        zb = None if name == "clear" else read_frame(folder, name+"_m", hw)
        pb = predict_and_save(name, b)
        if pa.keys() != pb.keys():
            raise ValueError(f"{gid}: A/B model heads differ")
        # An identical measurement is a null stimulus, not a failed decoder.
        dy = np.abs(b-a)
        pair = group.get("pair") or {}
        for region, mask in regions(valid, origin, sensor, za, zb, c["split_regions"]):
            if not mask.any():
                continue
            input_change = float(np.mean(dy, where=mask, dtype=np.float64))
            for stage, p in pa.items():
                stats = measure(p, pb[stage], za, zb, mask,
                                min_change_m=c["min_change_m"], tie_m=c["tie_m"])
                if stats["nonfinite_pixels"]:
                    raise ValueError(f"{gid}: nonfinite samples inside valid mask")
                row = dict(model=model_label, head=stage, experiment=group["kind"], control=name,
                           region=region, depths_m="/".join(map(str, group.get("depths_m", []))),
                           group=gid, source=group.get("source"), seed=group.get("seed"),
                           target_xy=group.get("target_xy"), angle_diff_deg=pair.get("angle_difference_deg"),
                           radial_tv=pair.get("radial_tv"), measurement_mae=input_change,
                           low_stimulus=input_change <= c["min_input_change"], **stats)
                rows.append(row)
                if region == "all":
                    if row["low_stimulus"]:
                        print("  [warning] negligible A/B input contrast in scored area; "
                              "do not infer optical sensitivity from this pair.", flush=True)
                    print(f"  {name}/{stage} input_MAE={input_change:.6g} "
                          f"beta={stats['beta']} direction={stats['direction_accuracy']}", flush=True)
                    if c["save_previews"]:
                        comparison(out/f"{name}_{stage}.png", f"{model_label} {gid} {name}  {stage}",
                                   a, b, za, zb, p, pb[stage], mask, manifest["depth_range_m"], row,
                                   c["preview_width"])
        del b, zb, pb, dy
    return rows


def summarize(rows):
    pooled = defaultdict(list)
    keys = ("model", "head", "experiment", "control", "region", "depths_m")
    for row in rows:
        pooled[tuple(row[k] for k in keys)].append(row)
    summary = []
    for labels, group in pooled.items():
        stats = public(aggregate(group))
        n = stats["valid_pixels"]
        input_shift = sum(r["measurement_mae"]*r["valid_pixels"] for r in group)/n
        summary.append(dict(zip(keys, labels), groups=len(group),
                            low_stimulus_groups=sum(r["low_stimulus"] for r in group),
                            measurement_mae=input_shift, **stats))
    return summary


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=str),
                    encoding="utf-8")


def run(cfg):
    c = {**EVALUATION, **cfg}
    if not np.isfinite(c["min_input_change"]) or c["min_input_change"] < 0:
        raise ValueError("min_input_change must be nonnegative and finite")
    path = Path(c["manifest"]).expanduser()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != "dh-encoding-v1" or not manifest.get("groups"):
        raise ValueError(f"{path}: expected a completed run_generate.py manifest")
    if not c["checkpoints"]:
        raise ValueError("Set at least one full My_code_12 checkpoint")
    for label, ck in c["checkpoints"].items():
        if not re.fullmatch(r"[\w-]+", label) or not Path(ck).is_file():
            raise ValueError(f"Use a simple name and existing My_code_12 checkpoint, got {label}={ck}")
    device = c["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    output = Path(c["output_root"]).expanduser() / datetime.now().strftime("eval_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    dump(output/"settings.json", c)
    dump(output/"input_manifest.json", manifest)
    rows = []
    for label, ck in c["checkpoints"].items():
        dest = output / label
        dest.mkdir()
        predict = load_predictor(ck, device, dict(c, probe_depth_range_m=manifest["depth_range_m"]),
                                 dest/"weight_load.json")
        for index, group in enumerate(manifest["groups"], 1):
            print(f"[{label} {index}/{len(manifest['groups'])}] {group['id']}", flush=True)
            rows.extend(evaluate_group(predict, group, manifest, path.parent, dest, label, c))
            write_csv(output/"per_case.csv", [public(r) for r in rows])
        del predict
    summary = summarize(rows)
    write_csv(output/"summary.csv", summary)
    dump(output/"summary.json", summary)
    contrasted = summarize([row for row in rows if not row["low_stimulus"]])
    if contrasted:
        write_csv(output/"summary_with_contrast.csv", contrasted)
    else:
        print("[warning] No group exceeded min_input_change.", flush=True)
    print(f"[ready] {output / 'summary.csv'}", flush=True)
    return output


if __name__ == "__main__":
    run(EVALUATION)
