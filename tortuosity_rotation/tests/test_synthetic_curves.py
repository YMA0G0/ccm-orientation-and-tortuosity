import os
import sys
import numpy as np
from scipy import integrate

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.geometry import extract_skeleton_segments, inscribed_circle_mask, rotate_mask
from src.metrics import compute_image_metrics


ANGLES = [0, 15, 30, 45, 60, 75, 90, 180, 270]
SHAPE = (384, 384)
CY, CX = (SHAPE[0] - 1) / 2.0, (SHAPE[1] - 1) / 2.0


def _rasterize_polyline(pts_yx: np.ndarray, thickness: float = 3.0) -> np.ndarray:
    """Rasterize a dense polyline onto a 384x384 binary mask by distance to segments."""
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    min_d2 = np.full(SHAPE, np.inf, dtype=np.float64)
    half_w = thickness / 2.0

    # Bounding box optimization
    y_min = max(0, int(np.floor(np.min(pts_yx[:, 0]) - half_w - 2)))
    y_max = min(SHAPE[0], int(np.ceil(np.max(pts_yx[:, 0]) + half_w + 2)))
    x_min = max(0, int(np.floor(np.min(pts_yx[:, 1]) - half_w - 2)))
    x_max = min(SHAPE[1], int(np.ceil(np.max(pts_yx[:, 1]) + half_w + 2)))

    sub_y = yy[y_min:y_max, x_min:x_max]
    sub_x = xx[y_min:y_max, x_min:x_max]
    sub_d2 = min_d2[y_min:y_max, x_min:x_max]

    for i in range(len(pts_yx) - 1):
        y0, x0 = pts_yx[i]
        y1, x1 = pts_yx[i + 1]
        dy, dx = y1 - y0, x1 - x0
        seg_len2 = dy * dy + dx * dx
        if seg_len2 < 1e-12:
            d2 = (sub_y - y0) ** 2 + (sub_x - x0) ** 2
        else:
            t = ((sub_y - y0) * dy + (sub_x - x0) * dx) / seg_len2
            t = np.clip(t, 0.0, 1.0)
            py = y0 + t * dy
            px = x0 + t * dx
            d2 = (sub_y - py) ** 2 + (sub_x - px) ** 2
        sub_d2 = np.minimum(sub_d2, d2)

    mask = np.zeros(SHAPE, dtype=bool)
    mask[y_min:y_max, x_min:x_max] = sub_d2 <= (half_w ** 2)
    return mask


def _analytic_sinusoid(amplitude: float, wavelength: float, x_half: float) -> dict[str, float]:
    omega = 2.0 * np.pi / wavelength

    def ds_dx(x: float) -> float:
        yp = amplitude * omega * np.cos(omega * x)
        return float(np.sqrt(1.0 + yp * yp))

    def kappa_ds_dx(x: float) -> float:
        yp = amplitude * omega * np.cos(omega * x)
        ypp = -amplitude * (omega ** 2) * np.sin(omega * x)
        # |y''| / (1 + y'^2)
        return float(abs(ypp) / (1.0 + yp * yp))

    arc_len, _ = integrate.quad(ds_dx, -x_half, x_half, limit=200)
    total_turn, _ = integrate.quad(kappa_ds_dx, -x_half, x_half, limit=200)
    y_start = amplitude * np.sin(omega * (-x_half))
    y_end = amplitude * np.sin(omega * x_half)
    chord = float(np.hypot(2.0 * x_half, y_end - y_start))
    mean_curv = total_turn / arc_len
    return {
        "arc_chord_ratio": arc_len / chord,
        "mean_abs_curvature": mean_curv,
        "turning_angle_per_length": mean_curv,
    }


def run_synthetic_suite(s_per_point: float = 4.0, turning_sigma: float = 4.0) -> list[dict]:
    """Run all synthetic curve tests across all 9 rotation angles and return error records."""
    circle_roi = inscribed_circle_mask(SHAPE)
    records: list[dict] = []

    # 1. Straight line (length 220 px)
    t_line = np.linspace(-110.0, 110.0, 441)
    line_pts = np.column_stack([CY + np.zeros_like(t_line), CX + t_line])
    line_mask = _rasterize_polyline(line_pts, thickness=3.0)

    # 2. Full circle of radius R = 80 px (for curvature & turning angle)
    r_circ = 80.0
    theta_full = np.linspace(0.0, 2.0 * np.pi, 721)
    circ_pts = np.column_stack([CY + r_circ * np.sin(theta_full), CX + r_circ * np.cos(theta_full)])
    circ_mask = _rasterize_polyline(circ_pts, thickness=3.0)

    # 3. Sinusoid: A = 25 px, wavelength = 120 px, x in [-120, 120]
    amp, lam, x_half = 25.0, 120.0, 120.0
    xs = np.linspace(-x_half, x_half, 601)
    ys = amp * np.sin(2.0 * np.pi * xs / lam)
    sin_pts = np.column_stack([CY + ys, CX + xs])
    sin_mask = _rasterize_polyline(sin_pts, thickness=3.0)
    sin_analytic = _analytic_sinusoid(amp, lam, x_half)

    cases = [
        (
            "line",
            line_mask,
            {"arc_chord_ratio": 1.0, "mean_abs_curvature": 0.0, "turning_angle_per_length": 0.0},
        ),
        (
            "circle_R80",
            circ_mask,
            {
                "arc_chord_ratio": float("nan"),
                "mean_abs_curvature": 1.0 / r_circ,
                "turning_angle_per_length": 1.0 / r_circ,
            },
        ),
        ("sinusoid_A25_L120", sin_mask, sin_analytic),
    ]

    for name, base_mask, analytic in cases:
        for angle in ANGLES:
            rot = rotate_mask(base_mask, angle) & circle_roi
            _, segs = extract_skeleton_segments(rot, min_length=20.0)
            m = compute_image_metrics(segs, s_per_point=s_per_point, turning_angle_sigma=turning_sigma)
            for metric_name, true_val in analytic.items():
                est_val = m[metric_name]
                if np.isnan(true_val):
                    continue
                abs_err = abs(est_val - true_val)
                rel_err = abs_err / true_val if abs(true_val) > 1e-12 else abs_err
                records.append(
                    {
                        "curve": name,
                        "angle": angle,
                        "metric": metric_name,
                        "analytic": true_val,
                        "estimated": est_val,
                        "abs_error": abs_err,
                        "rel_error": rel_err,
                    }
                )
    return records


def test_synthetic_line():
    recs = [r for r in run_synthetic_suite() if r["curve"] == "line"]
    assert len(recs) == 9 * 3
    for r in recs:
        if r["metric"] == "arc_chord_ratio":
            assert r["abs_error"] < 0.02, f"Line arc-chord error too high at {r['angle']}: {r}"
        else:
            assert r["abs_error"] < 0.005, f"Line {r['metric']} error too high at {r['angle']}: {r}"


def test_synthetic_circle():
    recs = [r for r in run_synthetic_suite() if r["curve"] == "circle_R80"]
    assert len(recs) == 9 * 2
    for r in recs:
        assert r["rel_error"] < 0.08, f"Circle {r['metric']} rel error too high at {r['angle']}: {r}"


def test_synthetic_sinusoid():
    recs = [r for r in run_synthetic_suite() if r["curve"] == "sinusoid_A25_L120"]
    assert len(recs) == 9 * 3
    for r in recs:
        if r["metric"] == "arc_chord_ratio":
            assert r["rel_error"] < 0.03, f"Sinusoid arc-chord rel error too high at {r['angle']}: {r}"
        else:
            assert r["rel_error"] < 0.12, f"Sinusoid {r['metric']} rel error too high at {r['angle']}: {r}"


if __name__ == "__main__":
    recs = run_synthetic_suite()
    import pandas as pd
    df = pd.DataFrame(recs)
    summary = df.groupby(["curve", "metric"]).agg(
        analytic=("analytic", "first"),
        est_mean=("estimated", "mean"),
        max_abs_err=("abs_error", "max"),
        max_rel_err=("rel_error", "max"),
    )
    print(summary.to_string())
