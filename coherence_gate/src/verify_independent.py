"""Independent verifier implementation of C_r, A_r, coverage, and toroidal null.

Implemented solely from PREREG.md (plus src/skeleton.py and src/spline_metrics.py
for the copied skeleton/spline helpers).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy import interpolate, ndimage
from scipy.spatial import cKDTree

from src.skeleton import extract_skeleton_segments

DATASET_DIR = os.environ.get("CCM_SEG_ANN_DIR", os.path.join(os.path.dirname(__file__), "..", "data", "CCM-Seg", "Dataset", "annotations"))
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "..", "results", "verification_independent_20.csv")

RADII = [20, 40, 80]
KS = [1, 3, 5]
N_NULL = 200
BINARIZE_THRESH = 127
MIN_SEG_LEN = 10.0
MIN_COMP_LEN = 20.0
SPLINE_S_PER_POINT = 4.0


def extract_retained_samples(mask_path: str):
    """Load mask, skeletonize, extract segments, fit splines, sample, and retain >=20px components."""
    arr = np.asarray(Image.open(mask_path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    h, w = arr.shape
    binary = arr > BINARIZE_THRESH

    skel, segments = extract_skeleton_segments(binary, min_length=0.0)
    if not np.any(skel) or not segments:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            h,
            w,
        )

    comp_map, _ = ndimage.label(skel, structure=np.ones((3, 3), dtype=np.int32))

    comp_samples: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for seg in segments:
        coords = seg["coords"]
        length = seg["length"]
        is_closed = seg["is_closed"]
        n_pix = len(coords) - (1 if is_closed else 0)
        if n_pix < 4 or len(coords) < 4 or length < MIN_SEG_LEN:
            continue

        y = coords[:, 0].astype(np.float64)
        x = coords[:, 1].astype(np.float64)
        diffs = np.diff(coords, axis=0)
        ds = np.hypot(diffs[:, 0], diffs[:, 1])
        s = np.concatenate([[0.0], np.cumsum(ds)])
        keep = np.concatenate([[True], ds > 1e-9])
        x, y, s = x[keep], y[keep], s[keep]
        if len(s) < 4:
            continue

        k = min(3, len(s) - 1)
        smoothing = SPLINE_S_PER_POINT * len(s)
        per = 1 if is_closed else 0
        try:
            tck, _ = interpolate.splprep([x, y], u=s, s=smoothing, k=k, per=per)
        except Exception:
            continue

        L = float(s[-1])
        if L <= 1e-12:
            continue
        n = max(1, round(L))
        u_j = (np.arange(n, dtype=np.float64) + 0.5) * (L / n)
        x_s, y_s = interpolate.splev(u_j, tck, der=0)
        dx, dy = interpolate.splev(u_j, tck, der=1)

        theta = np.arctan2(dy, dx) % np.pi
        wt = np.hypot(dx, dy) * (L / n)

        r0 = int(round(coords[0, 0]))
        c0 = int(round(coords[0, 1]))
        comp_id = int(comp_map[r0, c0])
        if comp_id <= 0:
            continue
        comp_samples.setdefault(comp_id, []).append(
            (
                np.asarray(x_s, dtype=np.float64),
                np.asarray(y_s, dtype=np.float64),
                np.asarray(theta, dtype=np.float64),
                np.asarray(wt, dtype=np.float64),
            )
        )

    xs, ys, thetas, ws, comps = [], [], [], [], []
    for comp_id in sorted(comp_samples.keys()):
        parts = comp_samples[comp_id]
        cx = np.concatenate([p[0] for p in parts])
        cy = np.concatenate([p[1] for p in parts])
        ct = np.concatenate([p[2] for p in parts])
        cw = np.concatenate([p[3] for p in parts])
        if float(np.sum(cw)) >= MIN_COMP_LEN:
            xs.append(cx)
            ys.append(cy)
            thetas.append(ct)
            ws.append(cw)
            comps.append(np.full(len(cx), comp_id, dtype=np.int64))

    if not xs:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            h,
            w,
        )

    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(thetas),
        np.concatenate(ws),
        np.concatenate(comps),
        h,
        w,
    )


def compute_coherence_grid(
    x: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    w: np.ndarray,
    comp: np.ndarray,
    h: int,
    w_img: int,
    radii: list[int],
    ks: list[int],
) -> dict[tuple[int, int], tuple[float, float, float]]:
    """Compute (C_r, A_r, coverage) for all (r, K) on a single sample configuration."""
    out: dict[tuple[int, int], tuple[float, float, float]] = {}
    if len(x) == 0:
        for r in radii:
            for k in ks:
                out[(r, k)] = (float("nan"), float("nan"), float("nan"))
        return out

    cos2 = np.cos(2.0 * theta)
    sin2 = np.sin(2.0 * theta)
    zq_cos = w * cos2
    zq_sin = w * sin2
    pts = np.column_stack([x, y])
    tree = cKDTree(pts)

    for r in radii:
        elig_mask = (x >= r) & (x <= (w_img - 1) - r) & (y >= r) & (y <= (h - 1) - r)
        elig_idx = np.flatnonzero(elig_mask)
        if len(elig_idx) == 0:
            for k in ks:
                out[(r, k)] = (float("nan"), float("nan"), float("nan"))
            continue

        total_elig_w = float(np.sum(w[elig_idx]))
        if total_elig_w <= 0.0:
            for k in ks:
                out[(r, k)] = (float("nan"), float("nan"), float("nan"))
            continue

        sum_wc = {k: 0.0 for k in ks}
        sum_wa = {k: 0.0 for k in ks}
        sum_w_cov = {k: 0.0 for k in ks}

        neighbors_list = tree.query_ball_point(pts[elig_idx], r=float(r))
        for i_elig, p_idx in enumerate(elig_idx):
            cand = np.asarray(neighbors_list[i_elig], dtype=np.int64)
            cand = cand[comp[cand] != comp[p_idx]]
            if len(cand) == 0:
                continue

            c_cand = comp[cand]
            d = np.hypot(x[cand] - x[p_idx], y[cand] - y[p_idx])

            u_comps, inv = np.unique(c_cand, return_inverse=True)
            n_c = len(u_comps)
            min_d = np.full(n_c, np.inf, dtype=np.float64)
            np.minimum.at(min_d, inv, d)

            order = np.lexsort((u_comps, min_d))
            rank_of_u = np.empty(n_c, dtype=np.int64)
            rank_of_u[order] = np.arange(n_c)
            q_rank = rank_of_u[inv]

            cw = np.cumsum(np.bincount(q_rank, weights=w[cand], minlength=n_c))
            cc = np.cumsum(np.bincount(q_rank, weights=zq_cos[cand], minlength=n_c))
            cs = np.cumsum(np.bincount(q_rank, weights=zq_sin[cand], minlength=n_c))

            wp = float(w[p_idx])
            c2p = float(cos2[p_idx])
            s2p = float(sin2[p_idx])

            for k in ks:
                if n_c < k:
                    continue
                swq = float(cw[k - 1])
                if swq <= 0.0:
                    continue
                scq = float(cc[k - 1])
                ssq = float(cs[k - 1])
                c_p = float(np.hypot(scq, ssq) / swq)
                a_p = float((scq * c2p + ssq * s2p) / swq)
                sum_wc[k] += wp * c_p
                sum_wa[k] += wp * a_p
                sum_w_cov[k] += wp

        for k in ks:
            cov = sum_w_cov[k] / total_elig_w
            if sum_w_cov[k] > 0.0:
                c_img = sum_wc[k] / sum_w_cov[k]
                a_img = sum_wa[k] / sum_w_cov[k]
            else:
                c_img = float("nan")
                a_img = float("nan")
            out[(r, k)] = (c_img, a_img, cov)

    return out


def compute_image_with_null(mask_path: str, filename: str):
    x, y, theta, w, comp, h, w_img = extract_retained_samples(mask_path)
    obs = compute_coherence_grid(x, y, theta, w, comp, h, w_img, RADII, KS)

    file_stem = int(os.path.splitext(filename)[0])
    rng = np.random.default_rng(np.random.SeedSequence([42, file_stem]))

    # Precompute per-component sample slices and weight-weighted centroids
    u_comps = np.unique(comp)
    comp_data = []
    for c_id in u_comps:
        idx = np.flatnonzero(comp == c_id)
        wc = w[idx]
        sw = float(np.sum(wc))
        cx = float(np.sum(wc * x[idx]) / sw)
        cy = float(np.sum(wc * y[idx]) / sw)
        comp_data.append((idx, x[idx] - cx, y[idx] - cy, theta[idx]))

    null_c: dict[tuple[int, int], list[float]] = {(r, k): [] for r in RADII for k in KS}
    null_a: dict[tuple[int, int], list[float]] = {(r, k): [] for r in RADII for k in KS}

    n_samples = len(x)
    for _ in range(N_NULL):
        if n_samples == 0:
            break
        x_new = np.empty(n_samples, dtype=np.float64)
        y_new = np.empty(n_samples, dtype=np.float64)
        t_new = np.empty(n_samples, dtype=np.float64)

        for idx, dx_c, dy_c, th_c in comp_data:
            phi = float(rng.uniform(0.0, 2.0 * np.pi))
            nx = float(rng.uniform(0.0, float(w_img)))
            ny = float(rng.uniform(0.0, float(h)))
            cphi = np.cos(phi)
            sphi = np.sin(phi)
            x_rot = cphi * dx_c - sphi * dy_c
            y_rot = sphi * dx_c + cphi * dy_c
            x_new[idx] = (nx + x_rot) % float(w_img)
            y_new[idx] = (ny + y_rot) % float(h)
            t_new[idx] = (th_c + phi) % np.pi

        res = compute_coherence_grid(x_new, y_new, t_new, w, comp, h, w_img, RADII, KS)
        for key, (c_val, a_val, _) in res.items():
            null_c[key].append(c_val)
            null_a[key].append(a_val)

    rows = []
    for r in RADII:
        for k in KS:
            c_obs, a_obs, cov = obs[(r, k)]
            c_draws = np.asarray(null_c[(r, k)], dtype=np.float64)
            a_draws = np.asarray(null_a[(r, k)], dtype=np.float64)
            valid_c = np.isfinite(c_draws)
            valid_a = np.isfinite(a_draws)
            null_mean_c = float(np.mean(c_draws[valid_c])) if np.any(valid_c) else float("nan")
            null_mean_a = float(np.mean(a_draws[valid_a])) if np.any(valid_a) else float("nan")
            n_nan_null = int(N_NULL - np.sum(valid_c)) if n_samples > 0 else N_NULL
            dc = c_obs - null_mean_c if np.isfinite(c_obs) and np.isfinite(null_mean_c) else float("nan")
            rows.append(
                {
                    "filename": filename,
                    "r": r,
                    "K": k,
                    "C_obs": c_obs,
                    "A_obs": a_obs,
                    "coverage": cov,
                    "null_mean_C": null_mean_c,
                    "null_mean_A": null_mean_a,
                    "dC": dc,
                    "n_nan_null": n_nan_null,
                }
            )
    return rows


def main():
    t0 = time.time()
    all_files = sorted(f for f in os.listdir(DATASET_DIR) if f.endswith(".png"))
    assert len(all_files) == 410, f"Expected 410 files, got {len(all_files)}"
    sel_idx = np.random.default_rng(42).choice(410, 20, replace=False)
    sel_files = [all_files[i] for i in sel_idx]

    all_rows = []
    for i, fn in enumerate(sel_files, 1):
        t_img = time.time()
        rows = compute_image_with_null(os.path.join(DATASET_DIR, fn), fn)
        all_rows.extend(rows)
        print(f"[{i}/20] {fn} done in {time.time() - t_img:.2f}s", flush=True)

    df = pd.DataFrame(all_rows)
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_CSV} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
