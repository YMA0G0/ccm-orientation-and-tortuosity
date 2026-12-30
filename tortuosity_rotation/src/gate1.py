import json
import math
import os
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy import interpolate

from src.data_loader import load_dataset_metadata
from src.geometry import extract_skeleton_segments


def compute_segment_pointwise_kappa(
    coords: np.ndarray,
    length: float,
    is_closed: bool,
    s_per_point: float = 4.0,
) -> np.ndarray:
    """Fit smooth B-spline to segment and return |kappa| (rad/px) sampled at ~1px spacing."""
    if len(coords) < 4 or length <= 1e-12:
        return np.array([], dtype=np.float64)

    y = coords[:, 0].astype(np.float64)
    x = coords[:, 1].astype(np.float64)
    diffs = np.diff(coords, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate([[0.0], np.cumsum(ds)])
    keep = np.concatenate([[True], ds > 1e-9])
    x, y, s = x[keep], y[keep], s[keep]
    if len(s) < 4:
        return np.array([], dtype=np.float64)

    k = min(3, len(s) - 1)
    smoothing = float(s_per_point) * len(s)
    per = 1 if is_closed else 0
    try:
        tck, _ = interpolate.splprep([x, y], u=s, s=smoothing, k=k, per=per)
    except Exception:
        return np.array([], dtype=np.float64)

    n_eval = max(10, int(round(length)))
    u_eval = np.linspace(0.0, s[-1], n_eval)
    dx, dy = interpolate.splev(u_eval, tck, der=1)
    ddx, ddy = interpolate.splev(u_eval, tck, der=2)
    speed = np.hypot(dx, dy)
    kappa = np.abs(dx * ddy - dy * ddx) / np.maximum(speed ** 3, 1e-12)
    return kappa[np.isfinite(kappa)]


def run_gate1(
    config_path: str = "config.yaml",
    splits_path: str = "splits.json",
    kernel_lengths: list[float] | None = None,
    s_per_point: float = 4.0,
    min_seg_length: float = 10.0,
    delta_theta_deg: float = 22.5,
) -> dict:
    if kernel_lengths is None:
        kernel_lengths = [6.0, 12.0, 16.0]

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    _, imgs_df = load_dataset_metadata(cfg)
    imgs_df = imgs_df.set_index("Filename")
    ann_dir = os.path.join(cfg["data"]["dataset_dir"], cfg["data"]["annotations_subdir"])

    train_files = splits["images"]["train"]
    kappas_by_group: dict[str, list[np.ndarray]] = {"Healthy=1": [], "Healthy=0": [], "All": []}

    for fname in train_files:
        healthy = str(imgs_df.loc[fname, "Healthy"])
        grp = "Healthy=1" if healthy == "1" else "Healthy=0"
        mask = np.array(Image.open(os.path.join(ann_dir, fname))) > 0
        _, segs = extract_skeleton_segments(mask, min_length=min_seg_length)
        for seg in segs:
            kap = compute_segment_pointwise_kappa(
                seg["coords"], seg["length"], seg["is_closed"], s_per_point=s_per_point
            )
            if len(kap) > 0:
                kappas_by_group[grp].append(kap)
                kappas_by_group["All"].append(kap)

    half_dth = delta_theta_deg / 2.0
    rows = []
    for grp, arr_list in kappas_by_group.items():
        all_kap = np.concatenate(arr_list) if arr_list else np.array([], dtype=np.float64)
        for L in kernel_lengths:
            turn_deg = np.degrees(all_kap * L)
            frac_half = float(np.mean(turn_deg > half_dth)) if len(turn_deg) > 0 else 0.0
            frac_full = float(np.mean(turn_deg > delta_theta_deg)) if len(turn_deg) > 0 else 0.0
            rows.append(
                {
                    "group": grp,
                    "kernel_L_px": L,
                    "n_skel_pixels": len(turn_deg),
                    "mean_deg": float(np.mean(turn_deg)),
                    "median_deg": float(np.median(turn_deg)),
                    "p75_deg": float(np.percentile(turn_deg, 75)),
                    "p90_deg": float(np.percentile(turn_deg, 90)),
                    "p95_deg": float(np.percentile(turn_deg, 95)),
                    "frac_gt_half_dtheta": frac_half,
                    "frac_gt_full_dtheta": frac_full,
                }
            )

    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/gate1_curvature_dist.csv", index=False)

    max_L = max(kernel_lengths)
    overall_max_L = df[(df["group"] == "All") & (df["kernel_L_px"] == max_L)].iloc[0]
    passed = bool(overall_max_L["frac_gt_half_dtheta"] >= 0.10)
    return {"passed": passed, "table": df, "max_L": max_L, "frac_at_max_L": float(overall_max_L["frac_gt_half_dtheta"])}


if __name__ == "__main__":
    res = run_gate1()
    print(res["table"].to_string(index=False))
    print(f"\nGATE 1 (L_max={res['max_L']} px, threshold=10.0% > 11.25 deg): "
          f"{res['frac_at_max_L']*100:.2f}% -> {'PASS' if res['passed'] else 'FAIL (STOP)'}")
