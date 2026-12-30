"""Local neighbour-orientation coherence C_r (PREREG "Feature pipeline" + "Null model").

Pipeline per mask:
  mask -> binarise (>127) -> skeletonize -> 8-connected components of the full
  skeleton -> junction-split segments (src.skeleton.extract_skeleton_segments)
  -> cubic smoothing spline per segment (fit copied from
  src.spline_metrics._fit_segment_spline) -> arc-length samples
  (x, y, theta mod pi, weight, component label, segment id)
  -> retained components (spline arc length >= 20 px)
  -> C_r, A_r, coverage at image level for every (r, K) on the grid
  -> toroidal rotate+translate null.

Core computation (`coherence_grid`) is fully vectorised: one cKDTree pair query at
r_max per configuration; per (sample p, other component c) aggregates are formed
with bincount (complex doubled-angle sums and weights per radius bin, cumulated
over radius bins) and a per-component nearest-distance query; K-nearest-other-
component selection is a stable argsort along the component axis (ties -> lower
component label first).

No labels / clinical data are used here.
"""
from __future__ import annotations

import numpy as np
from scipy import interpolate, ndimage
from scipy.spatial import cKDTree

from .skeleton import extract_skeleton_segments

STRUCT8 = np.ones((3, 3), dtype=np.int32)


# --------------------------------------------------------------------------
# Spline fit (copied from src/spline_metrics.py::_fit_segment_spline, which is
# a verbatim copy of proj26 src/metrics.py::_fit_segment_spline) - returns the
# spline representation instead of derivative arrays.
# --------------------------------------------------------------------------
def fit_segment_spline_tck(coords: np.ndarray, length: float, is_closed: bool,
                           s_per_point: float = 4.0):
    """Return (tck, L) or None. coords are (y, x) pixel coordinates in path order."""
    if len(coords) < 4 or length <= 1e-12:
        return None
    y = coords[:, 0].astype(np.float64)
    x = coords[:, 1].astype(np.float64)
    diffs = np.diff(coords, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate([[0.0], np.cumsum(ds)])
    keep = np.concatenate([[True], ds > 1e-9])
    x, y, s = x[keep], y[keep], s[keep]
    if len(s) < 4:
        return None
    k = min(3, len(s) - 1)
    smoothing = float(s_per_point) * len(s)
    per = 1 if is_closed else 0
    try:
        tck, _ = interpolate.splprep([x, y], u=s, s=smoothing, k=k, per=per)
    except Exception:
        return None
    return tck, float(s[-1])


def sample_segment(tck, L: float, spacing: float = 1.0):
    """Midpoint samples at u_j = (j + 0.5) L / n, n = max(1, round(L / spacing)).

    Returns x, y, theta (mod pi), w (= |dC/du| * L / n, local spline arc length).
    """
    n = max(1, int(round(L / spacing)))
    u = (np.arange(n) + 0.5) * (L / n)
    x, y = interpolate.splev(u, tck)
    dx, dy = interpolate.splev(u, tck, der=1)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dx = np.asarray(dx, dtype=np.float64)
    dy = np.asarray(dy, dtype=np.float64)
    theta = np.mod(np.arctan2(dy, dx), np.pi)
    w = np.hypot(dx, dy) * (L / n)
    return x, y, theta, w


def mask_to_samples(mask: np.ndarray, threshold: float = 127, s_per_point: float = 4.0,
                    min_segment_length: float = 10.0, min_component_length: float = 20.0,
                    spacing: float = 1.0, return_segments: bool = False):
    """Full raster -> skeleton -> spline -> samples pipeline.

    Returns dict with arrays x, y, theta, w, comp (component label of the full
    skeleton, retained components only), seg (segment id), plus H, W.
    If return_segments, also the raw segment list and the skeleton.
    """
    binary = np.asarray(mask) > threshold
    H, W = binary.shape
    skel, segments = extract_skeleton_segments(binary)
    comp_img, _ = ndimage.label(skel, structure=STRUCT8)

    xs, ys, ts, ws, cs, ss = [], [], [], [], [], []
    for seg_id, seg in enumerate(segments):
        coords = seg["coords"]
        if len(coords) < 4 or seg["length"] < min_segment_length:
            continue
        fit = fit_segment_spline_tck(coords, seg["length"], seg["is_closed"], s_per_point)
        if fit is None:
            continue
        tck, L = fit
        x, y, th, w = sample_segment(tck, L, spacing)
        c0 = int(comp_img[int(coords[0, 0]), int(coords[0, 1])])
        xs.append(x); ys.append(y); ts.append(th); ws.append(w)
        cs.append(np.full(len(x), c0, dtype=np.int64))
        ss.append(np.full(len(x), seg_id, dtype=np.int64))

    if xs:
        x = np.concatenate(xs); y = np.concatenate(ys); th = np.concatenate(ts)
        w = np.concatenate(ws); comp = np.concatenate(cs); seg = np.concatenate(ss)
        # retained components: total spline arc length of sampled segments >= threshold
        labs, inv = np.unique(comp, return_inverse=True)
        comp_len = np.bincount(inv, weights=w)
        keep = comp_len[inv] >= min_component_length
        x, y, th, w, comp, seg = x[keep], y[keep], th[keep], w[keep], comp[keep], seg[keep]
    else:
        x = y = th = w = np.zeros(0)
        comp = seg = np.zeros(0, dtype=np.int64)
    out = {"x": x, "y": y, "theta": th, "w": w, "comp": comp, "seg": seg, "H": H, "W": W}
    if return_segments:
        out["segments"] = segments
        out["skeleton"] = skel
    return out


# --------------------------------------------------------------------------
# Core: C_r, A_r, coverage for all (r, K) for one configuration of samples
# --------------------------------------------------------------------------
def _eligible(x, y, r, W, H):
    return (x >= r) & (x <= (W - 1) - r) & (y >= r) & (y <= (H - 1) - r)


def coherence_grid(x, y, theta, w, comp, radii, ks, W, H, return_points: bool = False):
    """Image-level C_r, A_r, coverage for every (r, K).

    x, y: sample positions (x = column, y = row); theta: tangent angle (any
    representative; only exp(2 i theta) is used); w: weights; comp: component labels.
    Returns {(r, K): dict(C, A, coverage, eligible_length, covered_length,
    n_covered_points)}; with return_points also per-point arrays Cp, Ap, covered,
    eligible under key "points".
    """
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64); w = np.asarray(w, dtype=np.float64)
    comp = np.asarray(comp)
    radii = sorted(float(r) for r in radii)
    ks = sorted(int(k) for k in ks)
    N = len(x)
    out = {}

    def _empty(eligible_len):
        return {"C": np.nan, "A": np.nan,
                "coverage": (0.0 if eligible_len > 0 else np.nan),
                "eligible_length": float(eligible_len), "covered_length": 0.0,
                "n_covered_points": 0}

    labs, cidx = np.unique(comp, return_inverse=True)  # cidx ascending in label
    nc = len(labs)
    r_min, r_max = radii[0], radii[-1]
    if N == 0 or nc < 2:
        for r in radii:
            el = float(np.sum(w[_eligible(x, y, r, W, H)])) if N else 0.0
            for k in ks:
                out[(r, k)] = _empty(el)
        if return_points:
            out["points"] = {}
        return out

    # candidate p: eligible at the smallest radius (eligibility is nested in r)
    p_cand = np.flatnonzero(_eligible(x, y, r_min, W, H))
    P = len(p_cand)
    if P == 0:
        for r in radii:
            for k in ks:
                out[(r, k)] = _empty(0.0)
        if return_points:
            out["points"] = {}
        return out
    prow = np.full(N, -1, dtype=np.int64)
    prow[p_cand] = np.arange(P)

    xy = np.column_stack([x, y])
    tree = cKDTree(xy)
    pairs = tree.query_pairs(r_max, output_type="ndarray")  # i < j, d <= r_max
    i = pairs[:, 0]; j = pairs[:, 1]
    del pairs
    diff_comp = cidx[i] != cidx[j]
    i = i[diff_comp]; j = j[diff_comp]
    d = np.hypot(x[i] - x[j], y[i] - y[j])
    in_r = d <= r_max
    i = i[in_r]; j = j[in_r]; d = d[in_r]
    # both directions (p, q); keep rows with p a candidate
    p = np.concatenate([i, j]); q = np.concatenate([j, i]); d = np.concatenate([d, d])
    del i, j
    keep = prow[p] >= 0
    p = prow[p[keep]]; q = q[keep]; d = d[keep]
    nb = len(radii)
    rb = np.searchsorted(np.asarray(radii), d, side="left")  # first radius with d <= r
    key = (p * nc + cidx[q]) * nb + rb
    z2 = np.exp(2j * theta)
    wz = w * z2
    size = P * nc * nb
    Sre = np.bincount(key, weights=wz.real[q], minlength=size).reshape(P, nc, nb)
    Sim = np.bincount(key, weights=wz.imag[q], minlength=size).reshape(P, nc, nb)
    Sw = np.bincount(key, weights=w[q], minlength=size).reshape(P, nc, nb)
    cnt = np.bincount(key, minlength=size).reshape(P, nc, nb)
    del key, p, q, d, rb
    Sre = np.cumsum(Sre, axis=2); Sim = np.cumsum(Sim, axis=2)
    Sw = np.cumsum(Sw, axis=2); cnt = np.cumsum(cnt, axis=2)

    # minimum distance from each candidate p to each other component (for ranking)
    dmin = np.full((P, nc), np.inf)
    pxy = xy[p_cand]
    for c in range(nc):
        members = cidx == c
        # only needed where component c has a sample within r_max of p
        rows = np.flatnonzero(cnt[:, c, -1] > 0)
        if len(rows) == 0:
            continue
        tc = cKDTree(xy[members])
        dd, _ = tc.query(pxy[rows], k=1)
        dmin[rows, c] = dd
    own = cidx[p_cand]
    dmin[np.arange(P), own] = np.inf  # never rank own component (also cnt == 0 there)

    zp_conj = np.conj(z2[p_cand])
    wp = w[p_cand]
    xp = x[p_cand]; yp = y[p_cand]
    points = {}
    for bi, r in enumerate(radii):
        elig = _eligible(xp, yp, r, W, H)
        el_len = float(np.sum(wp[elig]))
        present = cnt[:, :, bi] > 0          # component has >= 1 sample within r
        Dr = np.where(present, dmin, np.inf)
        order = np.argsort(Dr, axis=1, kind="stable")  # ties -> lower label
        Dsorted = np.take_along_axis(Dr, order, axis=1)
        for k in ks:
            if k > nc - 1:
                covered = np.zeros(P, dtype=bool)
            else:
                covered = elig & np.isfinite(Dsorted[:, k - 1])
            if not np.any(covered):
                out[(r, k)] = _empty(el_len)
                if return_points:
                    points[(r, k)] = {"eligible": elig, "covered": covered,
                                      "Cp": np.full(P, np.nan), "Ap": np.full(P, np.nan),
                                      "idx": p_cand}
                continue
            sel = order[covered, :k]
            rows = np.flatnonzero(covered)[:, None]
            sre = Sre[rows, sel, bi].sum(axis=1)
            sim = Sim[rows, sel, bi].sum(axis=1)
            sw = Sw[rows, sel, bi].sum(axis=1)
            s = (sre + 1j * sim)
            Cp = np.abs(s) / sw
            Ap = np.real(s * zp_conj[covered]) / sw
            wc = wp[covered]
            cov_len = float(np.sum(wc))
            out[(r, k)] = {
                "C": float(np.sum(wc * Cp) / cov_len),
                "A": float(np.sum(wc * Ap) / cov_len),
                "coverage": cov_len / el_len if el_len > 0 else np.nan,
                "eligible_length": el_len,
                "covered_length": cov_len,
                "n_covered_points": int(np.sum(covered)),
            }
            if return_points:
                Cfull = np.full(P, np.nan); Afull = np.full(P, np.nan)
                Cfull[covered] = Cp; Afull[covered] = Ap
                points[(r, k)] = {"eligible": elig, "covered": covered, "Cp": Cfull,
                                  "Ap": Afull, "idx": p_cand}
    if return_points:
        out["points"] = points
    return out


# --------------------------------------------------------------------------
# Null model
# --------------------------------------------------------------------------
def null_rng(file_stem) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([42, int(file_stem)]))


def null_configuration(x, y, theta, w, comp, W, H, rng):
    """One toroidal rotate+translate draw.

    Draw order per configuration (implementation decision): phi[c] ~ U[0, 2pi),
    then new centroid x ~ U[0, W), then new centroid y ~ U[0, H), each as a vector
    over retained components in ascending label order.
    """
    labs, cidx = np.unique(comp, return_inverse=True)
    nc = len(labs)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=nc)
    ncx = rng.uniform(0.0, W, size=nc)
    ncy = rng.uniform(0.0, H, size=nc)
    wsum = np.bincount(cidx, weights=w, minlength=nc)
    cx = np.bincount(cidx, weights=w * x, minlength=nc) / wsum
    cy = np.bincount(cidx, weights=w * y, minlength=nc) / wsum
    ph = phi[cidx]
    c, s = np.cos(ph), np.sin(ph)
    dx = x - cx[cidx]; dy = y - cy[cidx]
    xr = c * dx - s * dy   # rotated offset about the weighted centroid
    yr = s * dx + c * dy
    xn = np.mod(ncx[cidx] + xr, W)
    yn = np.mod(ncy[cidx] + yr, H)
    tn = np.mod(theta + ph, np.pi)
    return xn, yn, tn


def coherence_with_null(samples: dict, radii, ks, n_null: int, file_stem, rng=None):
    """Observed grid + null summary for every (r, K). Same draws for all r, K."""
    x, y, th, w, comp = (samples[k] for k in ("x", "y", "theta", "w", "comp"))
    W, H = samples["W"], samples["H"]
    obs = coherence_grid(x, y, th, w, comp, radii, ks, W, H)
    if rng is None:
        rng = null_rng(file_stem)
    keys = [(float(r), int(k)) for r in sorted(radii) for k in sorted(ks)]
    nullC = {kk: np.full(n_null, np.nan) for kk in keys}
    nullA = {kk: np.full(n_null, np.nan) for kk in keys}
    nullCov = {kk: np.full(n_null, np.nan) for kk in keys}
    nc = len(np.unique(comp))
    for b in range(n_null):
        if len(x) == 0:
            break
        xn, yn, tn = null_configuration(x, y, th, w, comp, W, H, rng)
        g = coherence_grid(xn, yn, tn, w, comp, radii, ks, W, H)
        for kk in keys:
            nullC[kk][b] = g[kk]["C"]; nullA[kk][b] = g[kk]["A"]
            nullCov[kk][b] = g[kk]["coverage"]
    rows = []
    for kk in keys:
        o = obs[kk]
        cn = nullC[kk]; valid = np.isfinite(cn)
        nv = int(valid.sum())
        mC = float(np.mean(cn[valid])) if nv else np.nan
        sdC = float(np.std(cn[valid], ddof=1)) if nv >= 2 else np.nan
        an = nullA[kk]; va = np.isfinite(an)
        mA = float(np.mean(an[va])) if va.any() else np.nan
        cv = nullCov[kk]; vc = np.isfinite(cv)
        mCov = float(np.mean(cv[vc])) if vc.any() else np.nan
        rows.append({
            "r": kk[0], "K": kk[1],
            "C_obs": o["C"], "A_obs": o["A"], "coverage": o["coverage"],
            "eligible_length": o["eligible_length"], "covered_length": o["covered_length"],
            "n_covered_points": o["n_covered_points"],
            "null_mean_C": mC, "null_sd_C": sdC, "null_n_valid": nv,
            "null_mean_A": mA, "null_mean_coverage": mCov,
            "dC": o["C"] - mC, "dA": o["A"] - mA,
            "n_samples": int(len(x)), "n_components_grid": int(nc),
        })
    return rows
