# Corneal Nerve Tortuosity Stability Under Image Rotation

## 1. Dataset Inspection (CCM-Seg, Zenodo 18779434)
- **Location**: `<CCM_SEG_DATASET_DIR>/` (alongside `Dataset.zip` and an extra `re-annotations/` directory containing 20 files).
- **File counts & matching**: `images/` = 410 PNGs, `annotations/` = 410 PNGs; 0 unmatched files between `images/`, `annotations/`, and `data.xlsx` (`Images` sheet).
- **Image dimensions & pixel values**: All 410 images are `384x384` RGB; all 410 annotation masks are `384x384` grayscale (`L`) with binary pixel values `{0, 255}`.
- **Subjects**: `data.xlsx` has sheets `Subjects` (88 data rows) and `Images` (410 data rows). Across `Set ID` in `{1, 2}`, there are **88 unique `(Set ID, Subject ID)` subjects** (note: `Subject ID` alone has only 54 unique values due to ID reuse across sets).
- **License**: Zenodo record `18779434` states **CC-BY-4.0** (Creative Commons Attribution 4.0 International).

## 2. Reproduction
One command reproduces all unit tests, metrics, statistical analyses, plots, and skeleton overlays:
```bash
python3 run_all.py --config config.yaml
```
All settings and the fixed random seed (`seed: 42`) are defined in [config.yaml](config.yaml).

## 3. Synthetic Curve Validation (Pre-Analysis Gate)
Rasterized 3 px-wide curves on a `384x384` canvas were rotated across `[0, 15, 30, 45, 60, 75, 90, 180, 270]` degrees (`min_length=20` px, `spline_s_per_point=4.0`, `turning_angle_sigma=4.0`). All tests passed (`results/synthetic_validation.csv`):

| Curve | Metric | Analytic | Est. Mean | Max Abs Err | Max Rel Err |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `line` | `arc_chord_ratio` | 1.000000 | 1.001401 | 0.003293 | 0.33% |
| `line` | `mean_abs_curvature` | 0.000000 | 0.000016 | 0.000028 | — |
| `line` | `turning_angle_per_length` | 0.000000 | 0.001370 | 0.002346 | — |
| `circle_R80` | `mean_abs_curvature` | 0.012500 | 0.012651 | 0.000171 | 1.37% |
| `circle_R80` | `turning_angle_per_length` | 0.012500 | 0.012529 | 0.000033 | 0.27% |
| `sinusoid_A25_L120` | `arc_chord_ratio` | 1.343488 | 1.349681 | 0.013937 | 1.04% |
| `sinusoid_A25_L120` | `mean_abs_curvature` | 0.022787 | 0.022744 | 0.000120 | 0.53% |
| `sinusoid_A25_L120` | `turning_angle_per_length` | 0.022787 | 0.023713 | 0.002039 | 8.95% |

## 4. Statistical Results
- **ICC form**: **ICC(2,1)** (two-way random effects, single measures, absolute agreement), with 95% CI from a 1,000-iteration cluster bootstrap over the 88 subjects (`seed=42`).
- **SD ratio**: RMS within-image SD across angles divided by between-subject SD (0-degree subject means).
- **Quartile shift**: Fraction of `(image, non-zero angle)` observations changing quartile relative to fixed 0-degree cut-offs (and fraction of images changing at least once).
- **Pre-set decision rule**: Stable iff `ICC(2,1) CI_low >= 0.90` AND `SD ratio <= 0.25`.

### Primary Setting (`min_length = 20` px, `spline_s_per_point = 4.0`, `n = 410` images, `88` subjects)
| Metric | Angle Group | ICC(2,1) | 95% CI | SD Ratio | Q-Shift (Pooled) | Q-Shift (Any Angle) | Stable |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | :---: |
| `arc_chord_ratio` | `all` | 0.490 | [0.413, 0.908] | 1.306 | 0.173 | 0.476 | **False** |
| `arc_chord_ratio` | `exact_90_180_270` | 0.667 | [0.646, 0.931] | 1.242 | 0.126 | 0.227 | **False** |
| `arc_chord_ratio` | `interpolated` | 0.385 | [0.322, 0.912] | 1.416 | 0.200 | 0.449 | **False** |
| `mean_abs_curvature` | `all` | 0.978 | [0.970, 0.982] | 0.181 | 0.154 | 0.412 | **True** |
| `mean_abs_curvature` | `exact_90_180_270` | 0.986 | [0.981, 0.989] | 0.142 | 0.138 | 0.239 | **True** |
| `mean_abs_curvature` | `interpolated` | 0.975 | [0.967, 0.980] | 0.192 | 0.164 | 0.380 | **True** |
| `turning_angle_per_length` | `all` | 0.975 | [0.967, 0.979] | 0.174 | 0.157 | 0.473 | **True** |
| `turning_angle_per_length` | `exact_90_180_270` | 0.989 | [0.985, 0.991] | 0.117 | 0.111 | 0.195 | **True** |
| `turning_angle_per_length` | `interpolated` | 0.971 | [0.962, 0.977] | 0.185 | 0.185 | 0.437 | **True** |

*Note on `arc_chord_ratio`*: While 95% of `(image, angle)` values are `<= 1.125` (median `1.046`, 99th percentile `1.438`), a small number of images contain U-shaped/near-loop segments with near-zero chord length (e.g., `12402.png` reaches `12.67` at 30 deg vs `6.26` at 45 deg and `9.35` at 90 deg), driving high within-image variance even for exact 90/180/270 rotations (due to skeletonization scan-order tie-breaking at endpoints/junctions).

### Sensitivity Across `min_length` (`10, 20, 40` px, `angle_group = all`, `s_per_point = 4.0`)
- `arc_chord_ratio`: `ICC(2,1) = 0.490 / 0.490 / 0.505`, `SD ratio = 1.303 / 1.306 / 1.314` (`Stable = False` for all).
- `mean_abs_curvature`: `ICC(2,1) = 0.977 / 0.978 / 0.974`, `SD ratio = 0.181 / 0.181 / 0.217` (`Stable = True` for all).
- `turning_angle_per_length`: `ICC(2,1) = 0.976 / 0.975 / 0.968`, `SD ratio = 0.168 / 0.174 / 0.205` (`Stable = True` for all).

### Sensitivity Across `spline_s_per_point` (`1.0, 4.0, 8.0`, `angle_group = all`, `min_length = 20` px)
- `mean_abs_curvature`: `ICC(2,1) = 0.981 / 0.978 / 0.977`, `SD ratio = 0.166 / 0.181 / 0.182` (`Stable = True` for all).
- `arc_chord_ratio`: `ICC(2,1) = 0.493 / 0.490 / 0.492`, `SD ratio = 1.301 / 1.306 / 1.295` (`Stable = False` for all).

Full tables are in [results/results_summary.csv](results/results_summary.csv) and [results/per_image_metrics.csv](results/per_image_metrics.csv).

## 5. Deliverables
- Summary CSV: [results/results_summary.csv](results/results_summary.csv)
- Per-image CSV: [results/per_image_metrics.csv](results/per_image_metrics.csv)
- Plots: [results/plot_arc_chord_ratio.png](results/plot_arc_chord_ratio.png), [results/plot_mean_abs_curvature.png](results/plot_mean_abs_curvature.png), [results/plot_turning_angle_per_length.png](results/plot_turning_angle_per_length.png)
- Visual skeleton overlays (10 images at 0 deg vs 45 deg): `results/overlays/overlay_01_*.png` .. `overlay_10_*.png`

## 6. Deviations & Implementation Notes
1. **Dataset subdirectory**: Files on disk are under `<CCM_SEG_DATASET_DIR>/` (with an extra `re-annotations/` folder of 20 files), rather than directly in `<CCM_SEG_ROOT>/`.
2. **Excel parsing**: `openpyxl` was not installed in the Python environment; `data.xlsx` was parsed using Python stdlib `zipfile` + `xml.etree.ElementTree`.
3. **Subject key**: Subjects were grouped by `(Set ID, Subject ID)` (88 unique subjects) rather than `Subject ID` alone (54 unique integers).
4. **Inscribed circle boundary**: Radius was set to `(min(H, W) - 1) / 2.0 = 191.5` px centered at `(191.5, 191.5)` and applied before `skeletonize`, guaranteeing all analyzed pixels remain strictly inside `[0, 383] x [0, 383]` under any rotation.
5. **Arc length & turning angle smoothing**: Raw 8-connected pixel step sums overestimated straight-line arc-chord ratio by up to 7.5% at 15 deg in synthetic unit tests; therefore `arc_chord_ratio` uses the spline-smoothed arc length (`s = s_per_point * N`) and `turning_angle_per_length` uses a Gaussian-smoothed polyline (`sigma = 4.0` px) to suppress discrete staircase noise.
