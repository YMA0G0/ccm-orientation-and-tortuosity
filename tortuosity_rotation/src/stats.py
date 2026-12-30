import numpy as np
import pandas as pd


def compute_icc_2_1(y: np.ndarray) -> tuple[float, float]:
    """
    Compute ICC(2,1) (two-way random effects, single measures, absolute agreement)
    and ICC(3,1) (two-way mixed, consistency) for an (n_targets, k_raters) matrix.
    """
    n, k = y.shape
    if n < 2 or k < 2:
        return float("nan"), float("nan")

    grand_mean = np.mean(y)
    row_means = np.mean(y, axis=1)
    col_means = np.mean(y, axis=0)

    ss_total = float(np.sum((y - grand_mean) ** 2))
    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))

    denom_2_1 = ms_rows + (k - 1) * ms_err + (k * (ms_cols - ms_err) / n)
    icc_2_1 = (ms_rows - ms_err) / denom_2_1 if denom_2_1 > 1e-18 else float("nan")

    denom_3_1 = ms_rows + (k - 1) * ms_err
    icc_3_1 = (ms_rows - ms_err) / denom_3_1 if denom_3_1 > 1e-18 else float("nan")
    return float(icc_2_1), float(icc_3_1)


def analyze_metric_stability(
    df: pd.DataFrame,
    metric_col: str,
    angles: list[int],
    bootstrap_n: int = 1000,
    ci_alpha: float = 0.05,
    icc_threshold: float = 0.90,
    sd_ratio_threshold: float = 0.25,
    seed: int = 42,
) -> dict:
    """Compute ICC(2,1) with subject-level bootstrap 95% CI, SD ratio, and quartile shifts."""
    sub = df[df["angle_deg"].isin(angles)].copy()
    piv = sub.pivot(index="filename", columns="angle_deg", values=metric_col)
    # Keep only complete cases across all angles in this subset
    piv = piv[angles].dropna(axis=0, how="any")
    n_images = len(piv)

    subj_map = sub.drop_duplicates("filename").set_index("filename")["subject_key"]
    subjects = subj_map.loc[piv.index].values
    y = piv.to_numpy(dtype=np.float64)

    icc_2_1, icc_3_1 = compute_icc_2_1(y)

    # Subject-level cluster bootstrap for 95% CI
    unique_subjs, subj_inv = np.unique(subjects, return_inverse=True)
    n_subj = len(unique_subjs)
    subj_to_rows = [np.where(subj_inv == i)[0] for i in range(n_subj)]

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(bootstrap_n, dtype=np.float64)
    for b in range(bootstrap_n):
        sampled_subjs = rng.integers(0, n_subj, size=n_subj)
        rows = np.concatenate([subj_to_rows[s] for s in sampled_subjs])
        boot_vals[b], _ = compute_icc_2_1(y[rows])

    lo_q = 100.0 * (ci_alpha / 2.0)
    hi_q = 100.0 * (1.0 - ci_alpha / 2.0)
    icc_ci_low, icc_ci_high = np.nanpercentile(boot_vals, [lo_q, hi_q])

    # Within-image SD across angles (RMS of per-image SDs)
    within_vars = np.var(y, axis=1, ddof=1)
    within_sd = float(np.sqrt(np.mean(within_vars)))

    # Between-subject SD (at 0-deg baseline, averaged per subject)
    y0 = piv[0].to_numpy(dtype=np.float64)
    df0 = pd.DataFrame({"subject_key": subjects, "val": y0})
    subj_means = df0.groupby("subject_key")["val"].mean().to_numpy(dtype=np.float64)
    between_subj_sd = float(np.std(subj_means, ddof=1))
    sd_ratio = within_sd / between_subj_sd if between_subj_sd > 1e-18 else float("nan")

    # Quartile shifts relative to 0 degrees (cut-offs fixed at 0 degrees)
    q_cuts = np.quantile(y0, [0.25, 0.50, 0.75])
    q0 = np.digitize(y0, q_cuts, right=False)
    nonzero_angles = [a for a in angles if a != 0]
    if nonzero_angles:
        y_nz = piv[nonzero_angles].to_numpy(dtype=np.float64)
        q_nz = np.digitize(y_nz, q_cuts, right=False)
        changed = q_nz != q0[:, None]
        q_change_pooled = float(np.mean(changed))
        q_change_any = float(np.mean(np.any(changed, axis=1)))
    else:
        q_change_pooled = 0.0
        q_change_any = 0.0

    stable = bool((icc_ci_low >= icc_threshold) and (sd_ratio <= sd_ratio_threshold))

    return {
        "n_images": n_images,
        "n_subjects": n_subj,
        "baseline_mean": float(np.mean(y0)),
        "baseline_sd": float(np.std(y0, ddof=1)),
        "icc_2_1": icc_2_1,
        "icc_2_1_ci_low": float(icc_ci_low),
        "icc_2_1_ci_high": float(icc_ci_high),
        "icc_3_1": icc_3_1,
        "within_image_sd": within_sd,
        "between_subject_sd": between_subj_sd,
        "sd_ratio": sd_ratio,
        "quartile_change_frac_pooled": q_change_pooled,
        "quartile_change_frac_any_angle": q_change_any,
        "stable": stable,
    }
