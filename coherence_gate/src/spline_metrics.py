import numpy as np
from scipy import interpolate, ndimage


def _fit_segment_spline(
    coords: np.ndarray,
    length: float,
    is_closed: bool,
    s_per_point: float,
):
    """Fit a B-spline to segment (y, x) coordinates and return (u_eval, dx, dy, ddx, ddy)."""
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

    n_eval = max(100, int(np.ceil(length * 4)))
    u_eval = np.linspace(0.0, s[-1], n_eval)
    dx, dy = interpolate.splev(u_eval, tck, der=1)
    ddx, ddy = interpolate.splev(u_eval, tck, der=2)
    return u_eval, dx, dy, ddx, ddy


def segment_arc_chord_ratio(
    coords: np.ndarray,
    length: float,
    is_closed: bool,
    s_per_point: float = 1.0,
) -> float:
    """Compute spline-smoothed arc-chord ratio for an open segment (NaN for closed loops)."""
    if is_closed or len(coords) < 2:
        return float("nan")
    chord = float(np.hypot(coords[-1, 0] - coords[0, 0], coords[-1, 1] - coords[0, 1]))
    if chord <= 1e-12:
        return float("nan")
    fitted = _fit_segment_spline(coords, length, is_closed, s_per_point)
    if fitted is None:
        return length / chord
    u_eval, dx, dy, _, _ = fitted
    arc_len = float(np.trapezoid(np.hypot(dx, dy), u_eval))
    return arc_len / chord


def segment_mean_abs_curvature(
    coords: np.ndarray,
    length: float,
    is_closed: bool,
    s_per_point: float = 1.0,
) -> float:
    """Compute spline-smoothed mean absolute curvature along a segment."""
    fitted = _fit_segment_spline(coords, length, is_closed, s_per_point)
    if fitted is None:
        return float("nan")
    u_eval, dx, dy, ddx, ddy = fitted

    speed = np.hypot(dx, dy)
    valid = speed > 1e-9
    if np.sum(valid) < 2:
        return float("nan")

    kappa = np.abs(dx * ddy - dy * ddx) / np.maximum(speed ** 3, 1e-12)
    total_curve_len = float(np.trapezoid(speed, u_eval))
    if total_curve_len <= 1e-12:
        return float("nan")
    total_abs_turn = float(np.trapezoid(kappa * speed, u_eval))
    return total_abs_turn / total_curve_len


def segment_turning_angle_per_length(
    coords: np.ndarray,
    is_closed: bool,
    sigma: float = 2.0,
) -> float:
    """Compute total absolute turning angle per unit length on a Gaussian-smoothed polyline."""
    if len(coords) < 3:
        return float("nan")

    pts = coords[:-1] if is_closed else coords
    if len(pts) < 3:
        return float("nan")

    mode = "wrap" if is_closed else "nearest"
    y_s = ndimage.gaussian_filter1d(pts[:, 0].astype(np.float64), sigma=sigma, mode=mode)
    x_s = ndimage.gaussian_filter1d(pts[:, 1].astype(np.float64), sigma=sigma, mode=mode)

    if is_closed:
        y_s = np.append(y_s, y_s[0])
        x_s = np.append(x_s, x_s[0])

    dy = np.diff(y_s)
    dx = np.diff(x_s)
    ds = np.hypot(dx, dy)
    valid = ds > 1e-9
    if np.sum(valid) < 2:
        return float("nan")

    theta = np.arctan2(dy[valid], dx[valid])
    dtheta = np.diff(theta)
    if is_closed:
        dtheta = np.append(dtheta, theta[0] - theta[-1])
    # Wrap to [-pi, pi]
    dtheta = (dtheta + np.pi) % (2.0 * np.pi) - np.pi

    total_len = float(np.sum(ds[valid]))
    if total_len <= 1e-12:
        return float("nan")
    return float(np.sum(np.abs(dtheta))) / total_len


def compute_segment_metrics(
    seg: dict,
    s_per_point: float = 1.0,
    turning_angle_sigma: float = 4.0,
) -> dict[str, float]:
    """Compute all 3 tortuosity metrics for a single segment with a single spline fit."""
    coords = seg["coords"]
    length = seg["length"]
    is_closed = seg["is_closed"]

    fitted = _fit_segment_spline(coords, length, is_closed, s_per_point)
    if fitted is not None:
        u_eval, dx, dy, ddx, ddy = fitted
        speed = np.hypot(dx, dy)
        total_curve_len = float(np.trapezoid(speed, u_eval))
        if np.sum(speed > 1e-9) >= 2 and total_curve_len > 1e-12:
            kappa = np.abs(dx * ddy - dy * ddx) / np.maximum(speed ** 3, 1e-12)
            curv = float(np.trapezoid(kappa * speed, u_eval)) / total_curve_len
        else:
            curv = float("nan")
        spline_len = total_curve_len
    else:
        curv = float("nan")
        spline_len = length

    if is_closed or len(coords) < 2:
        ac = float("nan")
    else:
        chord = float(np.hypot(coords[-1, 0] - coords[0, 0], coords[-1, 1] - coords[0, 1]))
        ac = (spline_len / chord) if chord > 1e-12 else float("nan")

    turn = segment_turning_angle_per_length(coords, is_closed, sigma=turning_angle_sigma)
    return {
        "length": length,
        "arc_chord_ratio": ac,
        "mean_abs_curvature": curv,
        "turning_angle_per_length": turn,
    }


def aggregate_segment_metrics(seg_metrics: list[dict[str, float]]) -> dict[str, float]:
    """Length-weighted average over a list of precomputed segment metric dicts."""
    if not seg_metrics:
        return {
            "arc_chord_ratio": float("nan"),
            "mean_abs_curvature": float("nan"),
            "turning_angle_per_length": float("nan"),
            "n_segments": 0,
            "total_length": 0.0,
        }
    w = np.array([m["length"] for m in seg_metrics], dtype=np.float64)

    def wmean(key: str) -> float:
        vals = np.array([m[key] for m in seg_metrics], dtype=np.float64)
        ok = np.isfinite(vals) & (w > 0)
        if not np.any(ok):
            return float("nan")
        return float(np.sum(vals[ok] * w[ok]) / np.sum(w[ok]))

    return {
        "arc_chord_ratio": wmean("arc_chord_ratio"),
        "mean_abs_curvature": wmean("mean_abs_curvature"),
        "turning_angle_per_length": wmean("turning_angle_per_length"),
        "n_segments": len(seg_metrics),
        "total_length": float(np.sum(w)),
    }


def compute_image_metrics(
    segments: list[dict],
    s_per_point: float = 1.0,
    turning_angle_sigma: float = 2.0,
) -> dict[str, float]:
    """Compute length-weighted tortuosity metrics across segments for one image."""
    if not segments:
        return {
            "arc_chord_ratio": float("nan"),
            "mean_abs_curvature": float("nan"),
            "turning_angle_per_length": float("nan"),
            "n_segments": 0,
            "total_length": 0.0,
        }

    lengths = np.array([seg["length"] for seg in segments], dtype=np.float64)
    ac_vals = np.array(
        [
            segment_arc_chord_ratio(seg["coords"], seg["length"], seg["is_closed"], s_per_point=s_per_point)
            for seg in segments
        ],
        dtype=np.float64,
    )
    curv_vals = np.array(
        [
            segment_mean_abs_curvature(seg["coords"], seg["length"], seg["is_closed"], s_per_point=s_per_point)
            for seg in segments
        ],
        dtype=np.float64,
    )
    turn_vals = np.array(
        [
            segment_turning_angle_per_length(seg["coords"], seg["is_closed"], sigma=turning_angle_sigma)
            for seg in segments
        ],
        dtype=np.float64,
    )

    def weighted_mean(vals: np.ndarray, w: np.ndarray) -> float:
        ok = np.isfinite(vals) & (w > 0)
        if not np.any(ok):
            return float("nan")
        return float(np.sum(vals[ok] * w[ok]) / np.sum(w[ok]))

    return {
        "arc_chord_ratio": weighted_mean(ac_vals, lengths),
        "mean_abs_curvature": weighted_mean(curv_vals, lengths),
        "turning_angle_per_length": weighted_mean(turn_vals, lengths),
        "n_segments": len(segments),
        "total_length": float(np.sum(lengths)),
    }
