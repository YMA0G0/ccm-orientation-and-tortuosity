import argparse
import os
import sys
import numpy as np
import pandas as pd
import yaml
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.data_loader import load_dataset_metadata
from src.geometry import extract_skeleton_segments, inscribed_circle_mask, rotate_mask
from src.metrics import aggregate_segment_metrics, compute_segment_metrics
from src.stats import analyze_metric_stability
from tests.test_synthetic_curves import run_synthetic_suite


def make_plots(per_img_df: pd.DataFrame, summary_df: pd.DataFrame, cfg: dict, out_dir: str) -> None:
    """Generate one diagnostic plot per tortuosity metric."""
    p_min = cfg["pipeline"]["primary_min_length"]
    p_sp = cfg["pipeline"]["primary_spline_s_per_point"]
    sub = per_img_df[
        (per_img_df["min_length"] == p_min) & (per_img_df["spline_s_per_point"] == p_sp)
    ].copy()

    angles = cfg["pipeline"]["angles_deg"]
    exact_set = set(cfg["pipeline"]["exact_angles_deg"])
    metrics_info = [
        ("arc_chord_ratio", "Arc-Chord Ratio", "plot_arc_chord_ratio.png"),
        ("mean_abs_curvature", "Mean Absolute Curvature (1/px)", "plot_mean_abs_curvature.png"),
        ("turning_angle_per_length", "Total Turning Angle / Length (rad/px)", "plot_turning_angle_per_length.png"),
    ]

    for col, label, fname in metrics_info:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

        # Left: distribution by angle (boxplot)
        data_by_ang = [sub[sub["angle_deg"] == a][col].dropna().values for a in angles]
        bp = axes[0].boxplot(data_by_ang, positions=range(len(angles)), patch_artist=True, showfliers=False)
        for idx, (patch, a) in enumerate(zip(bp["boxes"], angles)):
            if a == 0:
                patch.set_facecolor("#4c72b0")
            elif a in exact_set:
                patch.set_facecolor("#55a868")
            else:
                patch.set_facecolor("#dd8452")
        axes[0].set_xticks(range(len(angles)))
        axes[0].set_xticklabels([str(a) for a in angles])
        axes[0].set_xlabel("Rotation Angle (deg)")
        axes[0].set_ylabel(label)
        axes[0].set_title(f"{label} by Angle (min_len={p_min}px, s={p_sp})")
        axes[0].grid(axis="y", alpha=0.3)

        # Right: signed difference vs 0 deg
        piv = sub.pivot(index="filename", columns="angle_deg", values=col)
        nz_angles = [a for a in angles if a != 0]
        diffs = [((piv[a] - piv[0]).dropna().values) for a in nz_angles]
        bp2 = axes[1].boxplot(diffs, positions=range(len(nz_angles)), patch_artist=True, showfliers=False)
        for patch, a in zip(bp2["boxes"], nz_angles):
            patch.set_facecolor("#55a868" if a in exact_set else "#dd8452")
        axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        axes[1].set_xticks(range(len(nz_angles)))
        axes[1].set_xticklabels([str(a) for a in nz_angles])
        axes[1].set_xlabel("Rotation Angle (deg)")
        axes[1].set_ylabel(f"Delta {label} (vs 0 deg)")

        # Annotate ICC and SD ratio from summary_df
        row_all = summary_df[
            (summary_df["metric"] == col)
            & (summary_df["angle_group"] == "all")
            & (summary_df["min_length"] == p_min)
            & (summary_df["spline_s_per_point"] == p_sp)
        ].iloc[0]
        axes[1].set_title(
            f"ICC(2,1)={row_all['icc_2_1']:.3f} [{row_all['icc_2_1_ci_low']:.3f}, {row_all['icc_2_1_ci_high']:.3f}], "
            f"SD ratio={row_all['sd_ratio']:.3f}"
        )
        axes[1].grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=150)
        plt.close(fig)


def make_overlays(
    images_df: pd.DataFrame,
    cfg: dict,
    circle_roi: np.ndarray,
    overlays_dir: str,
) -> list[str]:
    """Generate 10 visual skeleton check overlays (0 deg vs 45 deg)."""
    os.makedirs(overlays_dir, exist_ok=True)
    ds_dir = cfg["data"]["dataset_dir"]
    img_dir = os.path.join(ds_dir, cfg["data"]["images_subdir"])
    ann_dir = os.path.join(ds_dir, cfg["data"]["annotations_subdir"])
    p_min = cfg["pipeline"]["primary_min_length"]
    num_overlays = cfg["outputs"]["num_overlays"]

    rng = np.random.default_rng(cfg["seed"])
    chosen = sorted(rng.choice(images_df["Filename"].values, size=num_overlays, replace=False))
    saved_paths: list[str] = []

    for idx, fname in enumerate(chosen, 1):
        raw_img = np.array(Image.open(os.path.join(img_dir, fname)).convert("RGB"))
        mask = np.array(Image.open(os.path.join(ann_dir, fname))) > 0

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for ax, ang in zip(axes, [0, 45]):
            rot_mask = rotate_mask(
                mask,
                ang,
                interpolation_order=cfg["pipeline"]["interpolation_order"],
                threshold=cfg["pipeline"]["mask_threshold"],
            ) & circle_roi
            skel, segs = extract_skeleton_segments(rot_mask, min_length=p_min)

            # Rotate raw image only for visualization
            if ang == 0:
                vis_img = raw_img.copy()
            else:
                vis_img = np.array(Image.fromarray(raw_img).rotate(ang, resample=Image.BILINEAR))

            ax.imshow(vis_img)
            # Draw inscribed circle boundary
            h, w = mask.shape
            theta = np.linspace(0, 2 * np.pi, 360)
            r = (min(h, w) - 1) / 2.0
            ax.plot((w - 1) / 2.0 + r * np.cos(theta), (h - 1) / 2.0 + r * np.sin(theta), "c--", linewidth=1.0)
            # Overlay raw skeleton in yellow, kept segments (>= min_length) in red
            ys_all, xs_all = np.where(skel)
            ax.scatter(xs_all, ys_all, s=0.5, c="yellow", alpha=0.5, label="Dropped (<20px) / all skel")
            for seg in segs:
                ax.plot(seg["coords"][:, 1], seg["coords"][:, 0], color="red", linewidth=1.2)
            ax.set_title(f"{fname} | {ang} deg | {len(segs)} segs (>={p_min}px)")
            ax.axis("off")

        fig.tight_layout()
        out_path = os.path.join(overlays_dir, f"overlay_{idx:02d}_{fname}")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths


def main(config_path: str, from_cache: bool = False) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["outputs"]["results_dir"]
    os.makedirs(out_dir, exist_ok=True)

    # Step 1: Run synthetic unit tests first; stop if any fail
    print("[1/4] Running synthetic curve unit tests...")
    synth_recs = run_synthetic_suite(
        s_per_point=cfg["pipeline"]["primary_spline_s_per_point"],
        turning_sigma=cfg["pipeline"]["turning_angle_sigma"],
    )
    synth_df = pd.DataFrame(synth_recs)
    synth_summary = synth_df.groupby(["curve", "metric"]).agg(
        analytic=("analytic", "first"),
        est_mean=("estimated", "mean"),
        max_abs_err=("abs_error", "max"),
        max_rel_err=("rel_error", "max"),
    ).reset_index()
    synth_summary.to_csv(os.path.join(out_dir, "synthetic_validation.csv"), index=False)
    print(synth_summary.to_string(index=False))

    # Enforce pass criteria
    for _, r in synth_summary.iterrows():
        if r["curve"] == "line" and r["metric"] == "arc_chord_ratio" and r["max_abs_err"] >= 0.02:
            raise RuntimeError(f"Synthetic test failed: {r.to_dict()}")
        if r["curve"] == "line" and r["metric"] != "arc_chord_ratio" and r["max_abs_err"] >= 0.005:
            raise RuntimeError(f"Synthetic test failed: {r.to_dict()}")
        if r["curve"] == "circle_R80" and r["max_rel_err"] >= 0.08:
            raise RuntimeError(f"Synthetic test failed: {r.to_dict()}")
        if r["curve"] == "sinusoid_A25_L120" and r["metric"] == "arc_chord_ratio" and r["max_rel_err"] >= 0.03:
            raise RuntimeError(f"Synthetic test failed: {r.to_dict()}")
        if r["curve"] == "sinusoid_A25_L120" and r["metric"] != "arc_chord_ratio" and r["max_rel_err"] >= 0.12:
            raise RuntimeError(f"Synthetic test failed: {r.to_dict()}")
    print("Synthetic unit tests PASSED.")

    # Step 2: Load dataset metadata & process all images
    print("[2/4] Processing dataset masks across all angles...")
    subjects_df, images_df = load_dataset_metadata(cfg)
    ds_dir = cfg["data"]["dataset_dir"]
    ann_dir = os.path.join(ds_dir, cfg["data"]["annotations_subdir"])

    angles = cfg["pipeline"]["angles_deg"]
    min_lengths = sorted(cfg["pipeline"]["min_segment_lengths"])
    min_len_base = min_lengths[0]
    s_values = cfg["pipeline"]["spline_s_per_point_values"]
    turn_sigma = cfg["pipeline"]["turning_angle_sigma"]
    interp_order = cfg["pipeline"]["interpolation_order"]
    mask_thresh = cfg["pipeline"]["mask_threshold"]

    # Determine image shape from first mask
    first_mask = np.array(Image.open(os.path.join(ann_dir, images_df.iloc[0]["Filename"])))
    circle_roi = inscribed_circle_mask(first_mask.shape)

    per_img_csv = os.path.join(out_dir, "per_image_metrics.csv")
    if from_cache and os.path.exists(per_img_csv):
        print("[2/4] Loading cached per_image_metrics.csv...", flush=True)
        per_img_df = pd.read_csv(per_img_csv)
    else:
        rows = []
        for i, row in images_df.iterrows():
            fname = row["Filename"]
            subj_key = row["subject_key"]
            mask = np.array(Image.open(os.path.join(ann_dir, fname))) > 0

            for ang in angles:
                rot = rotate_mask(mask, ang, interpolation_order=interp_order, threshold=mask_thresh) & circle_roi
                _, segs_base = extract_skeleton_segments(rot, min_length=min_len_base)

                for sp in s_values:
                    seg_metrics_base = [
                        compute_segment_metrics(s, s_per_point=sp, turning_angle_sigma=turn_sigma)
                        for s in segs_base
                    ]
                    for mlen in min_lengths:
                        filtered = [sm for sm in seg_metrics_base if sm["length"] >= mlen]
                        m = aggregate_segment_metrics(filtered)
                        rows.append(
                            {
                                "filename": fname,
                                "subject_key": subj_key,
                                "angle_deg": ang,
                                "min_length": mlen,
                                "spline_s_per_point": sp,
                                **m,
                            }
                        )
            if (i + 1) % 50 == 0 or (i + 1) == len(images_df):
                print(f"  Processed {i + 1}/{len(images_df)} images", flush=True)

        per_img_df = pd.DataFrame(rows)
        per_img_df.to_csv(per_img_csv, index=False)

    # Step 3: Statistical analysis
    print("[3/4] Running statistical analysis (ICC, subject bootstrap CI, SD ratio, quartiles)...")
    angle_groups = {
        "all": angles,
        "exact_90_180_270": [0] + cfg["pipeline"]["exact_angles_deg"],
        "interpolated": [0] + cfg["pipeline"]["interpolated_angles_deg"],
    }
    metrics = ["arc_chord_ratio", "mean_abs_curvature", "turning_angle_per_length"]

    summary_rows = []
    for mlen in min_lengths:
        for sp in s_values:
            # Avoid redundant rows for metrics that don't depend on spline_s_per_point?
            # Note: arc_chord_ratio also uses spline length, turning_angle_per_length does not.
            # Keeping all combinations in the table is completely uniform and transparent.
            sub_df = per_img_df[
                (per_img_df["min_length"] == mlen) & (per_img_df["spline_s_per_point"] == sp)
            ]
            for metric_col in metrics:
                for grp_name, grp_angles in angle_groups.items():
                    res = analyze_metric_stability(
                        sub_df,
                        metric_col=metric_col,
                        angles=grp_angles,
                        bootstrap_n=cfg["analysis"]["bootstrap_n"],
                        ci_alpha=cfg["analysis"]["ci_alpha"],
                        icc_threshold=cfg["analysis"]["icc_threshold"],
                        sd_ratio_threshold=cfg["analysis"]["sd_ratio_threshold"],
                        seed=cfg["seed"],
                    )
                    summary_rows.append(
                        {
                            "metric": metric_col,
                            "angle_group": grp_name,
                            "min_length": mlen,
                            "spline_s_per_point": sp,
                            **res,
                        }
                    )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "results_summary.csv"), index=False)

    # Step 4: Plots & Overlays
    print("[4/4] Generating plots and 10 skeleton check overlays...")
    make_plots(per_img_df, summary_df, cfg, out_dir)
    make_overlays(images_df, cfg, circle_roi, cfg["outputs"]["overlays_dir"])
    print("Done! All outputs written to", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Corneal nerve tortuosity rotation stability pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    parser.add_argument("--from-cache", action="store_true", help="Reuse cached per_image_metrics.csv if present.")
    args = parser.parse_args()
    main(args.config, from_cache=args.from_cache)
