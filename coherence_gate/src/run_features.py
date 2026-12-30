"""Run feature extraction + toroidal null model over binary nerve masks.

Blind to clinical labels: uses only `src.data_index.load_image_index`.
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from .coherence import coherence_with_null, mask_to_samples
from .data_index import load_image_index
from .features import compute_image_covariates

COLUMNS = [
    "filename",
    "set_id",
    "subject_key",
    "r",
    "K",
    "C_obs",
    "A_obs",
    "coverage",
    "eligible_length",
    "covered_length",
    "n_covered_points",
    "null_mean_C",
    "null_sd_C",
    "null_n_valid",
    "null_mean_A",
    "null_mean_coverage",
    "dC",
    "dA",
    "LD",
    "T",
    "n_components",
    "total_length",
]


def _process_one(task: tuple) -> tuple[str, float, list[dict]]:
    (
        filepath,
        filename,
        set_id,
        subject_key,
        cfg_pipe,
        radii,
        ks,
        n_null,
    ) = task
    t0 = time.perf_counter()
    mask = np.asarray(Image.open(filepath))
    if mask.ndim > 2:
        mask = mask[..., 0]

    samples = mask_to_samples(
        mask,
        threshold=cfg_pipe["binarize_threshold"],
        s_per_point=cfg_pipe["spline_s_per_point"],
        min_segment_length=cfg_pipe["min_segment_length_px"],
        min_component_length=cfg_pipe["min_component_length_px"],
        spacing=cfg_pipe["sample_spacing_px"],
        return_segments=True,
    )
    n_comp = int(len(np.unique(samples["comp"]))) if len(samples["comp"]) > 0 else 0
    covs = compute_image_covariates(
        samples["segments"],
        H=samples["H"],
        W=samples["W"],
        n_components=n_comp,
        s_per_point=cfg_pipe["spline_s_per_point"],
        tortuosity_min_segment_length=cfg_pipe["tortuosity_min_segment_length_px"],
    )
    # Free raw segments and skeleton before running null draws
    del samples["segments"], samples["skeleton"]

    stem = os.path.splitext(filename)[0]
    grid_rows = coherence_with_null(samples, radii, ks, n_null=n_null, file_stem=stem)
    out_rows = []
    for gr in grid_rows:
        r_val = int(gr["r"]) if float(gr["r"]).is_integer() else float(gr["r"])
        out_rows.append(
            {
                "filename": filename,
                "set_id": set_id,
                "subject_key": subject_key,
                "r": r_val,
                "K": int(gr["K"]),
                "C_obs": gr["C_obs"],
                "A_obs": gr["A_obs"],
                "coverage": gr["coverage"],
                "eligible_length": gr["eligible_length"],
                "covered_length": gr["covered_length"],
                "n_covered_points": gr["n_covered_points"],
                "null_mean_C": gr["null_mean_C"],
                "null_sd_C": gr["null_sd_C"],
                "null_n_valid": gr["null_n_valid"],
                "null_mean_A": gr["null_mean_A"],
                "null_mean_coverage": gr["null_mean_coverage"],
                "dC": gr["dC"],
                "dA": gr["dA"],
                "LD": covs["LD"],
                "T": covs["T"],
                "n_components": covs["n_components"],
                "total_length": covs["total_length"],
            }
        )
    elapsed = time.perf_counter() - t0
    return filename, elapsed, out_rows


def run_features(
    masks_dir: str,
    filenames: list[str],
    out_csv: str,
    cfg: dict,
    n_null: int | None = None,
    workers: int | None = None,
) -> pd.DataFrame:
    dataset_dir = cfg["data"]["dataset_dir"]
    xlsx_name = cfg["data"].get("metadata_xlsx", "data.xlsx")
    idx_df = load_image_index(dataset_dir, xlsx_name)
    meta_map = {
        row["Filename"]: (int(row["Set ID"]), str(row["subject_key"]))
        for _, row in idx_df.iterrows()
    }

    cfg_pipe = cfg["pipeline"]
    radii = cfg["coherence"]["radii"]
    ks = cfg["coherence"]["ks"]
    if n_null is None:
        n_null = int(cfg["coherence"]["n_null"])
    max_workers = min(8, os.cpu_count() or 1)
    if workers is not None:
        max_workers = max(1, min(8, int(workers)))

    tasks = []
    for fn in sorted(filenames):
        set_id, subject_key = meta_map.get(fn, (-1, ""))
        tasks.append(
            (
                os.path.join(masks_dir, fn),
                fn,
                set_id,
                subject_key,
                cfg_pipe,
                radii,
                ks,
                n_null,
            )
        )

    total = len(tasks)
    all_rows: list[dict] = []
    t_start = time.perf_counter()

    if max_workers == 1 or total <= 1:
        for i, task in enumerate(tasks, 1):
            fn, dt, rows = _process_one(task)
            all_rows.extend(rows)
            print(f"[{i}/{total}] {fn}: {dt:.2f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_process_one, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                fn, dt, rows = fut.result()
                all_rows.extend(rows)
                print(f"[{i}/{total}] {fn}: {dt:.2f}s", flush=True)

    df = pd.DataFrame(all_rows, columns=COLUMNS)
    df = df.sort_values(["filename", "r", "K"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    df.to_csv(out_csv, index=False)
    t_total = time.perf_counter() - t_start
    print(
        f"Wrote {len(df)} rows ({total} images) to {out_csv} in {t_total:.2f}s "
        f"({t_total / max(1, total):.2f}s/img wall)",
        flush=True,
    )
    return df


def main(cfg: dict) -> None:
    masks_dir = os.path.join(cfg["data"]["dataset_dir"], cfg["data"]["masks_subdir"])
    filenames = sorted(f for f in os.listdir(masks_dir) if f.lower().endswith(".png"))
    out_csv = cfg["outputs"]["features_csv"]
    run_features(masks_dir, filenames, out_csv, cfg)


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Compute per-image coherence features.")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--files", default=None, help="Comma-separated filenames (default: all *.png)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-null", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.files:
        filenames = [s.strip() for s in args.files.split(",") if s.strip()]
    else:
        filenames = sorted(
            f for f in os.listdir(args.masks_dir) if f.lower().endswith(".png")
        )

    run_features(
        masks_dir=args.masks_dir,
        filenames=filenames,
        out_csv=args.out,
        cfg=cfg,
        n_null=args.n_null,
        workers=args.workers,
    )


if __name__ == "__main__":
    _cli()
