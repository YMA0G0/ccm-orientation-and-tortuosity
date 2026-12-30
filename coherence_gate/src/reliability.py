"""Step 4: Blind reliability analysis and pre-registered gate evaluation.

Reads only blind feature CSVs (results/features_per_image.csv and
results/features_reannotations_20.csv). Never reads labels or data.xlsx.
"""
import argparse
import json
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import yaml


PRIMARY_METRICS = ["dC", "C_obs", "null_mean_C", "dA", "A_obs"]
S2_METRICS = ["dC", "C_obs", "coverage"]
COVARIATES = ["LD", "T", "coverage", "n_components"]


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Compute Spearman (rho, p) returning (nan, nan) for degenerate inputs."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    if len(xv) < 3 or np.std(xv) == 0.0 or np.std(yv) == 0.0:
        return float("nan"), float("nan")
    res = spearmanr(xv, yv)
    return float(res.statistic), float(res.pvalue)


def _unbalanced_icc_1_1(values: np.ndarray, clusters: np.ndarray) -> dict[str, float]:
    """One-way random-effects ICC(1,1) for unbalanced clusters (k >= 2, N > k)."""
    _, inv, counts = np.unique(clusters, return_inverse=True, return_counts=True)
    k = len(counts)
    n_total = len(values)
    if k < 2 or n_total <= k:
        return {
            "icc": float("nan"),
            "within_sd": float("nan"),
            "between_sd_anova": float("nan"),
            "n0": float("nan"),
        }

    grand_mean = float(np.mean(values))
    sums = np.bincount(inv, weights=values, minlength=k)
    means = sums / counts

    ssb = float(np.sum(counts * (means - grand_mean) ** 2))
    ssw = float(np.sum((values - means[inv]) ** 2))
    msb = ssb / (k - 1)
    msw = ssw / (n_total - k)

    n0 = float((n_total - np.sum(counts ** 2) / n_total) / (k - 1))
    denom = msb + (n0 - 1.0) * msw
    icc = float((msb - msw) / denom) if denom != 0.0 else float("nan")
    within_sd = float(np.sqrt(max(0.0, msw)))
    between_sd_anova = float(np.sqrt(max(0.0, (msb - msw) / n0))) if n0 > 0 else float("nan")
    return {
        "icc": icc,
        "within_sd": within_sd,
        "between_sd_anova": between_sd_anova,
        "n0": n0,
    }


def _bootstrap_icc(
    subject_arrays: list[np.ndarray],
    n_boot: int,
    seed: int,
) -> tuple[float, float, int]:
    """Subject-cluster bootstrap 95% percentile CI with fresh cluster IDs per draw."""
    k = len(subject_arrays)
    if k < 2 or n_boot <= 0:
        return float("nan"), float("nan"), 0

    rng = np.random.default_rng(seed)
    boot_iccs: list[float] = []
    for _ in range(n_boot):
        chosen = rng.integers(0, k, size=k)
        vals = np.concatenate([subject_arrays[idx] for idx in chosen])
        clusters = np.concatenate([
            np.full(len(subject_arrays[idx]), new_id, dtype=np.int64)
            for new_id, idx in enumerate(chosen)
        ])
        res = _unbalanced_icc_1_1(vals, clusters)
        if np.isfinite(res["icc"]):
            boot_iccs.append(res["icc"])

    if not boot_iccs:
        return float("nan"), float("nan"), 0
    low, high = np.percentile(boot_iccs, [2.5, 97.5])
    return float(low), float(high), len(boot_iccs)


def _compute_setting_metric_row(
    grp: pd.DataFrame,
    r: int,
    K: int,
    metric: str,
    subj_n_total: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute all reliability, spread, coverage, and correlation stats for one (r, K, metric)."""
    n_total_img = len(grp)
    valid_mask = grp[metric].notna()
    n_images_valid = int(valid_mask.sum())
    n_images_nan = int(n_total_img - n_images_valid)

    # Coverage over all images in grid cell (NaN -> 0 per PREREG)
    cov_all = grp["coverage"].fillna(0.0).to_numpy(dtype=float)
    cov_med = float(np.median(cov_all))
    cov_p25 = float(np.percentile(cov_all, 25))
    cov_p75 = float(np.percentile(cov_all, 75))
    cov_iqr = cov_p75 - cov_p25
    elig_sum = float(grp["eligible_length"].sum())
    cov_len_sum = float(grp["covered_length"].sum())
    frac_elig = float(cov_len_sum / elig_sum) if elig_sum > 0 else float("nan")

    # Subject-level aggregation (unweighted mean over valid images per subject)
    valid_df = grp.loc[valid_mask]
    subj_vals = valid_df.groupby("subject_key")[metric].mean()
    subj_n_valid = int(len(subj_vals))

    if subj_n_valid > 0:
        sv_arr = subj_vals.to_numpy(dtype=float)
        subj_mean = float(np.mean(sv_arr))
        subj_sd = float(np.std(sv_arr, ddof=1)) if subj_n_valid >= 2 else float("nan")
        subj_iqr = float(np.percentile(sv_arr, 75) - np.percentile(sv_arr, 25))
    else:
        subj_mean = float("nan")
        subj_sd = float("nan")
        subj_iqr = float("nan")

    # Subjects with >= 2 valid images for ICC(1,1) and within-subject SD
    subj_groups = [
        sub_df[metric].to_numpy(dtype=float)
        for _, sub_df in valid_df.groupby("subject_key")
        if len(sub_df) >= 2
    ]
    subj_n_ge2 = len(subj_groups)

    if subj_n_ge2 >= 2:
        vals_ge2 = np.concatenate(subj_groups)
        clusters_ge2 = np.concatenate([
            np.full(len(arr), i, dtype=np.int64) for i, arr in enumerate(subj_groups)
        ])
        icc_res = _unbalanced_icc_1_1(vals_ge2, clusters_ge2)
        icc = icc_res["icc"]
        within_sd = icc_res["within_sd"]
        between_sd_anova = icc_res["between_sd_anova"]
        bw_ratio = (
            float(between_sd_anova / within_sd)
            if np.isfinite(within_sd) and within_sd > 0
            else float("nan")
        )
        subj_within_ratio = (
            float(subj_sd / within_sd)
            if np.isfinite(subj_sd) and np.isfinite(within_sd) and within_sd > 0
            else float("nan")
        )
        icc_ci_low, icc_ci_high, icc_n_boot = _bootstrap_icc(subj_groups, n_boot, seed)
    else:
        icc = float("nan")
        within_sd = float("nan")
        between_sd_anova = float("nan")
        bw_ratio = float("nan")
        subj_within_ratio = float("nan")
        icc_ci_low = float("nan")
        icc_ci_high = float("nan")
        icc_n_boot = 0

    row: dict[str, Any] = {
        "r": int(r),
        "K": int(K),
        "metric": metric,
        "n_images_valid": n_images_valid,
        "n_images_nan": n_images_nan,
        "coverage_median": cov_med,
        "coverage_iqr": cov_iqr,
        "coverage_p25": cov_p25,
        "coverage_p75": cov_p75,
        "frac_eligible_length": frac_elig,
        "subj_n_total": subj_n_total,
        "subj_n_valid": subj_n_valid,
        "subj_n_ge2": subj_n_ge2,
        "subj_mean": subj_mean,
        "subj_sd": subj_sd,
        "subj_iqr": subj_iqr,
        "within_sd": within_sd,
        "between_sd_anova": between_sd_anova,
        "between_within_sd_ratio": bw_ratio,
        "subj_sd_within_sd_ratio": subj_within_ratio,
        "icc": icc,
        "icc_ci_low": icc_ci_low,
        "icc_ci_high": icc_ci_high,
        "icc_n_boot_valid": icc_n_boot,
    }

    # Image-level Spearman correlations
    m_img = grp[metric].to_numpy(dtype=float)
    for covar in COVARIATES:
        c_arr = grp[covar].fillna(0.0).to_numpy(dtype=float) if covar == "coverage" else grp[covar].to_numpy(dtype=float)
        rho, pval = _safe_spearman(m_img, c_arr)
        row[f"rho_{covar.lower()}_img"] = rho
        row[f"p_{covar.lower()}_img"] = pval

    # Subject-level Spearman correlations (unweighted mean of non-NaN values per subject)
    subj_df = grp.copy()
    subj_df["coverage"] = subj_df["coverage"].fillna(0.0)
    subj_means = subj_df.groupby("subject_key")[[metric] + COVARIATES].mean()
    m_subj = subj_means[metric].to_numpy(dtype=float)
    for covar in COVARIATES:
        rho, pval = _safe_spearman(m_subj, subj_means[covar].to_numpy(dtype=float))
        row[f"rho_{covar.lower()}_subj"] = rho
        row[f"p_{covar.lower()}_subj"] = pval

    return row


def compute_s2_reannotations(
    df_main: pd.DataFrame,
    df_re: pd.DataFrame,
    radii: list[int],
    ks: list[int],
) -> pd.DataFrame:
    """Compute S2 re-annotation agreement on the 20 re-annotated images."""
    merged = pd.merge(
        df_re,
        df_main,
        on=["filename", "r", "K"],
        suffixes=("_re", "_orig"),
        how="inner",
    )
    rows: list[dict[str, Any]] = []
    for r in radii:
        for K in ks:
            cell = merged[(merged["r"] == r) & (merged["K"] == K)]
            n_total = len(cell)
            for metric in S2_METRICS:
                if metric == "coverage":
                    x = cell[f"{metric}_orig"].fillna(0.0).to_numpy(dtype=float)
                    y = cell[f"{metric}_re"].fillna(0.0).to_numpy(dtype=float)
                else:
                    x = cell[f"{metric}_orig"].to_numpy(dtype=float)
                    y = cell[f"{metric}_re"].to_numpy(dtype=float)
                mask = np.isfinite(x) & np.isfinite(y)
                xv, yv = x[mask], y[mask]
                n_valid = int(len(xv))
                if n_valid > 0:
                    abs_diff = np.abs(yv - xv)
                    mean_ad = float(np.mean(abs_diff))
                    med_ad = float(np.median(abs_diff))
                else:
                    mean_ad = float("nan")
                    med_ad = float("nan")
                rho, pval = _safe_spearman(xv, yv)
                rows.append({
                    "r": int(r),
                    "K": int(K),
                    "metric": metric,
                    "n_total": n_total,
                    "n_valid_both": n_valid,
                    "mean_abs_diff": mean_ad,
                    "median_abs_diff": med_ad,
                    "spearman_rho": rho,
                    "spearman_p": pval,
                })
    return pd.DataFrame(rows)


def evaluate_gate(summary_df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the pre-registered GATE on primary r, K, metric=dC."""
    prim_r = int(cfg["coherence"]["primary_r"])
    prim_k = int(cfg["coherence"]["primary_k"])
    gate_cfg = cfg["gate"]

    sel = summary_df[
        (summary_df["r"] == prim_r)
        & (summary_df["K"] == prim_k)
        & (summary_df["metric"] == "dC")
    ]
    if len(sel) != 1:
        raise RuntimeError(f"Expected 1 primary row for r={prim_r}, K={prim_k}, dC; got {len(sel)}")
    row = sel.iloc[0]

    icc = float(row["icc"])
    rho_img = float(row["rho_ld_img"])
    rho_subj = float(row["rho_ld_subj"])
    med_cov = float(row["coverage_median"])

    icc_min = float(gate_cfg["icc_min"])
    rho_max = float(gate_cfg["abs_spearman_ld_max"])
    cov_min = float(gate_cfg["median_coverage_min"])

    checks = {
        "icc_ge_0_5": bool(np.isfinite(icc) and icc >= icc_min),
        "abs_rho_ld_image_lt_0_7": bool(np.isfinite(rho_img) and abs(rho_img) < rho_max),
        "abs_rho_ld_subject_lt_0_7": bool(np.isfinite(rho_subj) and abs(rho_subj) < rho_max),
        "median_coverage_ge_0_5": bool(np.isfinite(med_cov) and med_cov >= cov_min),
    }

    return {
        "primary_setting": {"r": prim_r, "K": prim_k, "metric": "dC"},
        "thresholds": {
            "icc_min": icc_min,
            "abs_spearman_ld_max": rho_max,
            "median_coverage_min": cov_min,
        },
        "values": {
            "icc": None if not np.isfinite(icc) else icc,
            "icc_ci_low": None if not np.isfinite(row["icc_ci_low"]) else float(row["icc_ci_low"]),
            "icc_ci_high": None if not np.isfinite(row["icc_ci_high"]) else float(row["icc_ci_high"]),
            "rho_ld_image": None if not np.isfinite(rho_img) else rho_img,
            "abs_rho_ld_image": None if not np.isfinite(rho_img) else abs(rho_img),
            "rho_ld_subject": None if not np.isfinite(rho_subj) else rho_subj,
            "abs_rho_ld_subject": None if not np.isfinite(rho_subj) else abs(rho_subj),
            "coverage_median": med_cov,
            "n_images_valid": int(row["n_images_valid"]),
            "subj_n_ge2": int(row["subj_n_ge2"]),
        },
        "checks": checks,
        "pass": bool(all(checks.values())),
    }


def _fmt(val: Any, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "NaN"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return f"{float(val):.{digits}f}"


def _markdown_metric_table(df: pd.DataFrame, metric: str) -> str:
    sub = df[df["metric"] == metric].sort_values(["r", "K"])
    lines = [
        "| r | K | n_img | cov_med (IQR) | frac_elig | subj (>=1 / >=2) | subj_mean (SD) | within_sd | bw_ratio | ICC(1,1) [95% CI] | rho(LD) img / subj | rho(T) img / subj |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in sub.iterrows():
        cov_str = f"{_fmt(row['coverage_median'])} ({_fmt(row['coverage_iqr'])})"
        subj_str = f"{int(row['subj_n_valid'])} / {int(row['subj_n_ge2'])}"
        sm_str = f"{_fmt(row['subj_mean'])} ({_fmt(row['subj_sd'])})"
        icc_str = f"{_fmt(row['icc'])} [{_fmt(row['icc_ci_low'])}, {_fmt(row['icc_ci_high'])}]"
        ld_str = f"{_fmt(row['rho_ld_img'])} / {_fmt(row['rho_ld_subj'])}"
        t_str = f"{_fmt(row['rho_t_img'])} / {_fmt(row['rho_t_subj'])}"
        lines.append(
            f"| {int(row['r'])} | {int(row['K'])} | {int(row['n_images_valid'])}/410 "
            f"| {cov_str} | {_fmt(row['frac_eligible_length'])} | {subj_str} | {sm_str} "
            f"| {_fmt(row['within_sd'])} | {_fmt(row['between_within_sd_ratio'])} | {icc_str} "
            f"| {ld_str} | {t_str} |"
        )
    return "\n".join(lines)


def _markdown_s2_table(s2_df: pd.DataFrame) -> str:
    lines = [
        "| r | K | metric | n_valid_both | mean |diff| | median |diff| | Spearman rho (p) |",
        "|---:|---:|:---|---:|---:|---:|---:|",
    ]
    for _, row in s2_df.sort_values(["metric", "r", "K"]).iterrows():
        rho_str = f"{_fmt(row['spearman_rho'])} ({_fmt(row['spearman_p'], 4)})"
        lines.append(
            f"| {int(row['r'])} | {int(row['K'])} | {row['metric']} | {int(row['n_valid_both'])}/{int(row['n_total'])} "
            f"| {_fmt(row['mean_abs_diff'], 4)} | {_fmt(row['median_abs_diff'], 4)} | {rho_str} |"
        )
    return "\n".join(lines)


def write_report(
    summary_df: pd.DataFrame,
    s2_df: pd.DataFrame,
    gate: dict[str, Any],
    out_path: str,
) -> None:
    """Write human-readable reliability_report.md."""
    verdict = "PASS" if gate["pass"] else "FAIL"
    vals = gate["values"]
    chks = gate["checks"]
    thr = gate["thresholds"]

    sections = [
        "# Step 4: Blind Reliability Report",
        "",
        f"## Pre-registered GATE Decision: **{verdict}**",
        "",
        f"Primary setting: `r = {gate['primary_setting']['r']}`, `K = {gate['primary_setting']['K']}`, `metric = {gate['primary_setting']['metric']}`.",
        "",
        "| Criterion | Value | Threshold | Result |",
        "|:---|---:|---:|:---:|",
        f"| `ICC(1,1)` (>=2 valid imgs/subj, n={vals['subj_n_ge2']}) | {_fmt(vals['icc'], 4)} [{_fmt(vals['icc_ci_low'], 4)}, {_fmt(vals['icc_ci_high'], 4)}] | >= {thr['icc_min']} | {'PASS' if chks['icc_ge_0_5'] else 'FAIL'} |",
        f"| `|Spearman rho(dC, LD)|` (image, n={vals['n_images_valid']}) | {_fmt(vals['abs_rho_ld_image'], 4)} (rho={_fmt(vals['rho_ld_image'], 4)}) | < {thr['abs_spearman_ld_max']} | {'PASS' if chks['abs_rho_ld_image_lt_0_7'] else 'FAIL'} |",
        f"| `|Spearman rho(dC, LD)|` (subject) | {_fmt(vals['abs_rho_ld_subject'], 4)} (rho={_fmt(vals['rho_ld_subject'], 4)}) | < {thr['abs_spearman_ld_max']} | {'PASS' if chks['abs_rho_ld_subject_lt_0_7'] else 'FAIL'} |",
        f"| Median coverage (410 images, NaN->0) | {_fmt(vals['coverage_median'], 4)} | >= {thr['median_coverage_min']} | {'PASS' if chks['median_coverage_ge_0_5'] else 'FAIL'} |",
        "",
        "Definitions: `frac_eligible_length = sum(covered_length) / sum(eligible_length)`; "
        "`within_sd = sqrt(MSW)` on subjects with >=2 valid images; "
        "`bw_ratio = between_sd_anova / within_sd` where `between_sd_anova = sqrt(max(0, (MSB - MSW)/n0))`; "
        "95% CI from 1000 subject-cluster bootstraps (`seed=42`, fresh cluster IDs per draw).",
        "",
        "## Primary Metric: `dC` (All 9 Settings)",
        "",
        _markdown_metric_table(summary_df, "dC"),
        "",
        "## Raw Coherence: `C_obs` (All 9 Settings)",
        "",
        _markdown_metric_table(summary_df, "C_obs"),
        "",
        "## Null Mean: `null_mean_C` (All 9 Settings)",
        "",
        _markdown_metric_table(summary_df, "null_mean_C"),
        "",
        "## Secondary S1: Alignment `dA` (All 9 Settings)",
        "",
        _markdown_metric_table(summary_df, "dA"),
        "",
        "## Secondary S1 (Raw): `A_obs` (All 9 Settings)",
        "",
        _markdown_metric_table(summary_df, "A_obs"),
        "",
        "## Secondary S2: Re-annotation Agreement (20 Images)",
        "",
        _markdown_s2_table(s2_df),
        "",
    ]
    with open(out_path, "w") as f:
        f.write("\n".join(sections))


def main(cfg: dict[str, Any]) -> None:
    """Run step 4 blind reliability analysis and write all outputs."""
    results_dir = cfg["outputs"]["results_dir"]
    features_csv = cfg["outputs"]["features_csv"]
    reannot_csv = os.path.join(results_dir, "features_reannotations_20.csv")

    df = pd.read_csv(features_csv)
    df_re = pd.read_csv(reannot_csv)

    radii = [int(x) for x in cfg["coherence"]["radii"]]
    ks = [int(x) for x in cfg["coherence"]["ks"]]
    n_boot = int(cfg["reliability"]["icc_bootstrap"])
    seed = int(cfg["seed"])
    subj_n_total = int(df["subject_key"].nunique())

    rows: list[dict[str, Any]] = []
    for r in radii:
        for K in ks:
            grp = df[(df["r"] == r) & (df["K"] == K)]
            for metric in PRIMARY_METRICS:
                rows.append(
                    _compute_setting_metric_row(
                        grp=grp,
                        r=r,
                        K=K,
                        metric=metric,
                        subj_n_total=subj_n_total,
                        n_boot=n_boot,
                        seed=seed,
                    )
                )

    summary_df = pd.DataFrame(rows)
    s2_df = compute_s2_reannotations(df, df_re, radii, ks)
    gate = evaluate_gate(summary_df, cfg)

    os.makedirs(results_dir, exist_ok=True)
    summary_df.to_csv(os.path.join(results_dir, "reliability_summary.csv"), index=False)
    s2_df.to_csv(os.path.join(results_dir, "reliability_s2_reannotations.csv"), index=False)
    with open(os.path.join(results_dir, "gate.json"), "w") as f:
        json.dump(gate, f, indent=2)
    write_report(
        summary_df=summary_df,
        s2_df=s2_df,
        gate=gate,
        out_path=os.path.join(results_dir, "reliability_report.md"),
    )
    print(f"Reliability complete. GATE pass={gate['pass']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)
