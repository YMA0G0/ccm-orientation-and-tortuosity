"""Tests for src/coherence.py and src/features.py (PREREG step 2)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage
from skimage.draw import line

from src.coherence import (
    coherence_grid,
    coherence_with_null,
    mask_to_samples,
)
from src.features import compute_image_covariates
from src.skeleton import rotate_mask


def _draw_thick_lines(
    segments_rc: list[tuple[int, int, int, int]],
    shape: tuple[int, int] = (384, 384),
) -> np.ndarray:
    """Rasterise line segments as ~3 px wide uint8 {0, 255} masks."""
    canvas = np.zeros(shape, dtype=bool)
    for r0, c0, r1, c1 in segments_rc:
        rr, cc = line(int(r0), int(c0), int(r1), int(c1))
        ok = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        canvas[rr[ok], cc[ok]] = True
    thick = ndimage.binary_dilation(canvas, structure=np.ones((3, 3), dtype=bool))
    return thick.astype(np.uint8) * 255


# ---------------------------------------------------------------------------
# Sample-level unit tests (bypassing rasterisation)
# ---------------------------------------------------------------------------

def test_angle_wrapping_exact():
    rng = np.random.default_rng(123)
    n = 60
    x = rng.uniform(50, 330, size=n)
    y = rng.uniform(50, 330, size=n)
    theta = rng.uniform(0, np.pi, size=n)
    w = rng.uniform(0.5, 1.5, size=n)
    comp = np.repeat(np.arange(1, 7), 10)

    g1 = coherence_grid(x, y, theta, w, comp, [20, 40], [1, 3], W=384, H=384)
    theta_shifted = theta + np.pi * rng.integers(-3, 4, size=n)
    g2 = coherence_grid(x, y, theta_shifted, w, comp, [20, 40], [1, 3], W=384, H=384)

    for key in g1:
        assert np.isclose(g1[key]["C"], g2[key]["C"], atol=1e-12, equal_nan=True)
        assert np.isclose(g1[key]["A"], g2[key]["A"], atol=1e-12, equal_nan=True)
        assert np.isclose(g1[key]["coverage"], g2[key]["coverage"], atol=1e-12, equal_nan=True)


def test_self_component_exclusion():
    # Single component alone: no covered points even with many points within r
    x = np.linspace(100, 200, 20)
    y = np.full(20, 192.0)
    th = np.zeros(20)
    w = np.ones(20)
    comp = np.ones(20, dtype=int)

    g1 = coherence_grid(x, y, th, w, comp, [40], [1, 3], W=384, H=384)
    assert g1[(40.0, 1)]["n_covered_points"] == 0
    assert np.isnan(g1[(40.0, 1)]["C"])
    assert g1[(40.0, 1)]["coverage"] == 0.0

    # Two components only see each other (K=1 covered, K=2 uncovered)
    x2 = np.concatenate([x, x])
    y2 = np.concatenate([y, y + 10.0])
    th2 = np.concatenate([np.zeros(20), np.full(20, np.pi / 4)])
    w2 = np.ones(40)
    comp2 = np.concatenate([np.ones(20, dtype=int), np.full(20, 2, dtype=int)])

    g2 = coherence_grid(x2, y2, th2, w2, comp2, [40], [1, 2], W=384, H=384)
    assert g2[(40.0, 1)]["n_covered_points"] == 40
    assert np.isclose(g2[(40.0, 1)]["C"], 1.0, atol=1e-12)
    # cos(2 * pi/4) = 0
    assert np.isclose(g2[(40.0, 1)]["A"], 0.0, atol=1e-12)
    assert g2[(40.0, 2)]["n_covered_points"] == 0
    assert np.isnan(g2[(40.0, 2)]["C"])


def test_eligibility_edge_rule_and_tie_breaking():
    # p at x=40.0 is eligible at r=40; q1 at x=39.5 is ineligible as p, but valid as q.
    # Two other components at equal distance (10 px) -> tie broken by lower label (comp 2 < comp 3).
    x = np.array([40.0, 39.5, 40.0])
    y = np.array([100.0, 100.0, 110.0])
    # comp 2 at distance 0.5? Wait: make both comp 2 and comp 3 at distance 10.0
    x = np.array([40.0, 30.0, 40.0])
    y = np.array([100.0, 100.0, 110.0])
    th = np.array([0.0, 0.0, np.pi / 2])
    w = np.array([1.0, 1.0, 1.0])
    comp = np.array([1, 3, 2])  # comp 2 at (40, 110) d=10; comp 3 at (30, 100) d=10

    g = coherence_grid(x, y, th, w, comp, [40], [1], W=384, H=384, return_points=True)
    # Only comp 1 (x=40, y=100) and comp 2 (x=40, y=110) are eligible at r=40 (x=30 is < 40)
    assert np.isclose(g[(40.0, 1)]["eligible_length"], 2.0)
    assert g[(40.0, 1)]["n_covered_points"] == 2
    # For comp 1: tie between comp 2 (d=10, theta=pi/2) and comp 3 (d=10, theta=0) -> selects comp 2 -> A = -1
    # For comp 2: only comp 1 (d=10, theta=0) is within r=40 (comp 3 is at sqrt(200)=14.14) -> A = -1
    assert np.isclose(g[(40.0, 1)]["A"], -1.0, atol=1e-12)
    assert np.isclose(g[(40.0, 1)]["C"], 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Full raster -> skeleton -> spline pipeline tests (PREREG step 2)
# ---------------------------------------------------------------------------

def test_parallel_lines_and_null():
    # 12 parallel lines at 15 deg, spacing 20 px
    segs = []
    for offset in range(60, 300, 20):
        segs.append((offset, 40, offset + 40, 340))
    mask = _draw_thick_lines(segs)
    samples = mask_to_samples(mask)
    rows = coherence_with_null(samples, [40], [3], n_null=20, file_stem="99901")
    row = rows[0]
    assert row["C_obs"] >= 0.99, f"Expected C >= 0.99, got {row['C_obs']}"
    assert row["dC"] > 0.3, f"Expected dC > 0.3 on parallel lines, got {row['dC']}"


def test_random_short_segments_dC():
    rng = np.random.default_rng(7)
    segs = []
    # 8x8 grid of cells, each 40x40, with one ~28 px random-orientation segment
    for gy in range(8):
        for gx in range(8):
            cy = 48 + gy * 40
            cx = 48 + gx * 40
            ang = rng.uniform(0.0, np.pi)
            half = 14.0
            dy = half * np.sin(ang)
            dx = half * np.cos(ang)
            segs.append((round(cy - dy), round(cx - dx), round(cy + dy), round(cx + dx)))
    mask = _draw_thick_lines(segs)
    samples = mask_to_samples(mask)
    rows = coherence_with_null(samples, [40], [3], n_null=20, file_stem="99902")
    row = rows[0]
    assert abs(row["dC"]) < 0.1, f"Expected |dC| < 0.1, got {row['dC']}"


@pytest.mark.xfail(
    reason="Genuine property of C_r for K=3 straight segments: E[|sum_1^3 e^{i*theta}/3|] ~ 0.53 > 0.35",
    strict=True,
)
def test_random_short_segments_raw_C():
    rng = np.random.default_rng(7)
    segs = []
    for gy in range(8):
        for gx in range(8):
            cy = 48 + gy * 40
            cx = 48 + gx * 40
            ang = rng.uniform(0.0, np.pi)
            half = 14.0
            dy = half * np.sin(ang)
            dx = half * np.cos(ang)
            segs.append((round(cy - dy), round(cx - dx), round(cy + dy), round(cx + dx)))
    mask = _draw_thick_lines(segs)
    samples = mask_to_samples(mask)
    rows = coherence_with_null(samples, [40], [3], n_null=20, file_stem="99902")
    row = rows[0]
    assert row["C_obs"] < 0.35, f"Measured C_obs={row['C_obs']:.4f} (expected < 0.35)"


def test_rotation_invariance():
    # Non-intersecting segments with varied angles, 18 px apart, inside central disk
    segs = [
        (120, 120, 135, 260),
        (138, 120, 155, 260),
        (156, 120, 178, 260),
        (174, 120, 205, 260),
        (192, 120, 230, 240),
        (215, 110, 265, 200),
    ]
    mask = _draw_thick_lines(segs)
    s0 = mask_to_samples(mask)
    c0 = coherence_grid(s0["x"], s0["y"], s0["theta"], s0["w"], s0["comp"], [40], [3], 384, 384)[(40.0, 3)]["C"]
    assert np.isfinite(c0)

    for ang in (90, 180, 270):
        rmask = rotate_mask(mask > 127, ang).astype(np.uint8) * 255
        sr = mask_to_samples(rmask)
        cr = coherence_grid(sr["x"], sr["y"], sr["theta"], sr["w"], sr["comp"], [40], [3], 384, 384)[(40.0, 3)]["C"]
        assert abs(cr - c0) <= 0.01, f"Angle {ang}: |{cr} - {c0}| > 0.01"

    for ang in (30, 45):
        rmask = rotate_mask(mask > 127, ang).astype(np.uint8) * 255
        sr = mask_to_samples(rmask)
        cr = coherence_grid(sr["x"], sr["y"], sr["theta"], sr["w"], sr["comp"], [40], [3], 384, 384)[(40.0, 3)]["C"]
        assert abs(cr - c0) <= 0.03, f"Angle {ang}: |{cr} - {c0}| > 0.03"


def test_density_change_and_resampling():
    # Parallel lines at spacings 10, 20, 30 px inside y in [90, 290]
    # At r=80, K=3: all three spacings have covered points, C >= 0.99, and coverage changes.
    covs = []
    for sp in (10, 20, 30):
        segs = [(y, 40, y, 344) for y in range(90, 291, sp)]
        mask = _draw_thick_lines(segs)
        s = mask_to_samples(mask)
        res = coherence_grid(s["x"], s["y"], s["theta"], s["w"], s["comp"], [80], [3], 384, 384)[(80.0, 3)]
        assert res["C"] >= 0.99, f"Spacing {sp}: C={res['C']}"
        covs.append(res["coverage"])
    assert max(covs) - min(covs) > 0.05, f"Expected coverage to vary with spacing, got {covs}"

    # Resampling same geometry at 0.5 px vs 1.0 px spacing changes C by <= 0.01
    segs = [
        (120, 80, 135, 300),
        (140, 80, 158, 300),
        (160, 80, 185, 300),
        (180, 80, 215, 300),
        (200, 80, 250, 280),
    ]
    mask = _draw_thick_lines(segs)
    s1 = mask_to_samples(mask, spacing=1.0)
    s05 = mask_to_samples(mask, spacing=0.5)
    c1 = coherence_grid(s1["x"], s1["y"], s1["theta"], s1["w"], s1["comp"], [40], [3], 384, 384)[(40.0, 3)]["C"]
    c05 = coherence_grid(s05["x"], s05["y"], s05["theta"], s05["w"], s05["comp"], [40], [3], 384, 384)[(40.0, 3)]["C"]
    assert np.isfinite(c1) and np.isfinite(c05)
    assert abs(c05 - c1) <= 0.01, f"Resampling 0.5 vs 1.0: |{c05} - {c1}| > 0.01"


def test_covariates_smoke():
    segs = [(100, 50, 100, 300), (150, 50, 150, 300)]
    mask = _draw_thick_lines(segs)
    s = mask_to_samples(mask, return_segments=True)
    cov = compute_image_covariates(s["segments"], H=s["H"], W=s["W"], n_components=2)
    assert cov["n_components"] == 2
    assert cov["total_length"] > 400.0
    assert np.isclose(cov["LD"], cov["total_length"] / (384 * 384))
    assert np.isfinite(cov["T"]) and cov["T"] < 0.01
