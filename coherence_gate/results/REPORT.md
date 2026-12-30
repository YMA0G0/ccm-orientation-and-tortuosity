# Local Neighbour-Orientation Coherence (C_r) of Corneal Nerves

**Outcome:** **STOPPED AT STEP 4 GATE (FAIL).** Clinical analysis (Step 5) and red-team checks (Step 6) were **not run**, and diabetic labels were never joined to images or subjects.

All definitions, thresholds, and stopping rules were pre-registered in [PREREG.md](../PREREG.md) (`sha256: dc2727b749098e6dc0df49774202c7350efee0a7daaeaf986344b5d1b1e1dfd9`) before any `C_r` computation on real data.

---

## 1. Data Audit (Step 1)
Full details: [audit_report.md](audit_report.md), [audit_counts.json](audit_counts.json).
- **Files & Formats:** `annotations/` (410 PNGs), `images/` (410 PNGs), `re-annotations/` (20 PNGs), all `384x384`; all masks binary `{0, 255}` with 0 all-zero masks. Zero filename mismatches with `data.xlsx` (`Images` sheet).
- **Subjects:** 88 unique `(Set ID, Subject ID)` subjects (`Set 1`: 34 subjects, 210 images; `Set 2`: 54 subjects, 200 images). Images per subject: min 1, median 4, max 15, mean 4.66.
- **Diabetic Status (`Healthy` column, group counts only):**
  - `Set 1`: 0 diabetic, 34 healthy (210 images) — Set 1 is 100% healthy.
  - `Set 2`: 27 diabetic, 27 healthy (80 / 120 images).
- **Re-annotations:** 10 from Set 1, 10 from Set 2 (6 distinct subjects), all matching `annotations/`.
- **Licence:** `CC-BY-4.0` (verified via Zenodo record `18779434`).

---

## 2. Metric Implementation & Synthetic Validation (Step 2)
Full details: [metric_builder_report.md](metric_builder_report.md), [tests/test_coherence.py](../tests/test_coherence.py).
Running `pytest -v tests/test_coherence.py` (with `n_null=20` for synthetic tests): **8 passed, 1 xfailed** in 4.37 s:
- `test_angle_wrapping_exact`: **PASS** (`theta` vs `theta + k*pi` identical within `1e-12`).
- `test_self_component_exclusion`: **PASS** (single component `n_covered=0`; 2 components at `K=1`: `C=1.0`, `A=0.0`; at `K=2`: `n_covered=0`).
- `test_eligibility_edge_rule_and_tie_breaking`: **PASS** (`eligible_length=2.0`, `C=1.0`, `A=-1.0`).
- `test_parallel_lines_and_null` (`r=40, K=3`): **PASS** (`C_obs=1.0000 >= 0.99`, `null_mean_C=0.5524`, `dC=0.4476 > 0.3`).
- `test_random_short_segments_dC` (`r=40, K=3`): **PASS** (`|dC|=0.0511 < 0.1`, `null_mean_C=0.5809`).
- `test_random_short_segments_raw_C` (`r=40, K=3`): **XFAIL** (`C_obs=0.5298` vs PREREG `< 0.35`; genuine property of `C_r` for `K=3` straight segments since `E[|1/3 sum_1^3 e^{i*alpha}|] ~ 0.526 > 0.35`, confirming why null subtraction `dC` is required).
- `test_rotation_invariance` (`r=40, K=3`): **PASS** (`c0=0.9885`; max `|diff| = 0.0004` for 90/180/270 deg `<= 0.01`; `0.0003` for 30/45 deg `<= 0.03`).
- `test_density_change_and_resampling`: **PASS** (spacings 10/20/30 at `r=80, K=3`: `C=1.0000`, `coverage=[1.0, 1.0, 0.7143]`; 0.5 vs 1.0 px resampling at `r=40, K=3`: `|diff|=4.7e-6 <= 0.01`).
- `test_covariates_smoke`: **PASS** (`n_components=2`, `T < 0.01`).

---

## 3. Independent Verification (Step 3)
Full details: [verification_report.md](verification_report.md), [src/verify_independent.py](../src/verify_independent.py).
An independent implementation from `PREREG.md` alone was compared against `src/coherence.py` on 20 randomly selected images (`180` `(filename, r, K)` rows):
- `C_obs`: max `|diff| = 2.331468e-15` (0 NaN mismatches, 0 > 0.02) — **PASS**.
- `coverage`: max `|diff| = 1.554312e-15` (0 NaN mismatches, 0 > 0.02) — **PASS**.
- `null_mean_C`: max `|diff| = 0.333138` (29 finite rows > 0.02, 5 NaN mismatches) under independent RNG draw order. Diagnostic check matching RNG draw order on the 4 worst-case images gave `< 1e-12` difference across all 36 rows, confirming the difference was purely `n_null=200` Monte Carlo variance (especially when `null_n_valid` is small) rather than a code bug.
- Code review: **PASS** (zero self-neighbour, edge-eligibility, angle-wrapping, or label-leak bugs).

---

## 4. Blind Reliability & Gate (Step 4)
Full details: [reliability_report.md](reliability_report.md), [reliability_summary.csv](reliability_summary.csv), [gate.json](gate.json).
All 410 masks were processed in `1071.10 s` (17m 52s, `2.61 s/img` wall) into [features_per_image.csv](features_per_image.csv) (3,690 rows).

### Gate Decision (Primary: `r = 40`, `K = 3`, `dC`) — **FAIL (`pass: false`)**
| Criterion | Threshold | Measured | Result |
|---|---|---:|---|
| `ICC(1,1)` | `>= 0.5` | `0.0052` (95% CI `[-0.1829, 0.2451]`, `n_img=74/410`, `subj_ge2=16`) | **FAIL** |
| `|Spearman rho(dC, LD)|` (image) | `< 0.7` | `0.1536` | **PASS** |
| `|Spearman rho(dC, LD)|` (subject) | `< 0.7` | `0.3101` | **PASS** |
| Median coverage (410 images, NaN->0) | `>= 0.50` | `0.0000` (`frac_eligible_length = 0.007`) | **FAIL** |

### All 9 `(r, K)` Settings for `dC` (Blind, 410 images / 88 subjects)
| r | K | n_img | cov_med (IQR) | frac_elig | subj (>=1 / >=2) | subj_mean (SD) | within_sd | bw_ratio | ICC(1,1) [95% CI] | rho(LD) img / subj | rho(T) img / subj |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1 | 304/410 | 0.041 (0.097) | 0.068 | 79 / 58 | 0.057 (0.034) | 0.046 | 0.318 | 0.092 [-0.008, 0.199] | 0.246 / 0.317 | 0.532 / 0.602 |
| 20 | 3 | 3/410 | 0.000 (0.000) | 0.000 | 3 / 0 | 0.149 (0.267) | NaN | NaN | NaN [NaN, NaN] | 0.500 / 1.000 | -1.000 / -1.000 |
| 20 | 5 | 0/410 | 0.000 (0.000) | 0.000 | 0 / 0 | NaN (NaN) | NaN | NaN | NaN [NaN, NaN] | NaN / NaN | NaN / NaN |
| 40 | 1 | 363/410 | 0.226 (0.323) | 0.288 | 86 / 71 | 0.052 (0.038) | 0.057 | 0.212 | 0.043 [-0.044, 0.148] | -0.050 / -0.155 | 0.105 / 0.136 |
| **40** | **3** | **74/410** | **0.000 (0.000)** | **0.007** | **27 / 16** | **0.211 (0.099)** | **0.121** | **0.072** | **0.005 [-0.183, 0.245]** | **0.154 / 0.310** | **-0.267 / -0.450** |
| 40 | 5 | 2/410 | 0.000 (0.000) | 0.000 | 2 / 0 | 0.387 (0.078) | NaN | NaN | NaN [NaN, NaN] | NaN / NaN | NaN / NaN |
| 80 | 1 | 384/410 | 0.684 (0.569) | 0.633 | 87 / 72 | 0.023 (0.053) | 0.071 | 0.485 | 0.190 [0.062, 0.295] | -0.193 / -0.331 | -0.121 / -0.228 |
| 80 | 3 | 186/410 | 0.000 (0.159) | 0.132 | 51 / 34 | 0.219 (0.097) | 0.124 | 0.475 | 0.184 [0.032, 0.326] | -0.085 / -0.320 | -0.493 / -0.709 |
| 80 | 5 | 47/410 | 0.000 (0.000) | 0.015 | 19 / 8 | 0.240 (0.114) | 0.143 | 0.000 | -0.146 [-0.262, 0.253] | 0.449 / 0.639 | -0.522 / -0.367 |

Even at the most favourable setting (`r = 80, K = 1`, `coverage_median = 0.684`), `ICC(1,1)` of `dC` is only `0.190` (`95% CI [0.062, 0.295]`).

### Secondary Analyses (S1 & S2, Non-Gating)
- **S1 (`dA`, alignment):** Across all 9 settings, `ICC(1,1)` of `dA` ranged from `0.115` to `0.305` (`r=40, K=3`: `0.305 [0.068, 0.408]`; `r=80, K=1`: `0.191 [0.068, 0.328]`; `r=80, K=3`: `0.295 [0.106, 0.444]`), and `dA` correlated negatively with tortuosity `T` (`rho = -0.619` to `-0.694` at subject level for `r >= 40, K <= 3`).
- **S2 (Re-annotations, 20 images):** [reliability_s2_reannotations.csv](reliability_s2_reannotations.csv). Where both masks had valid `dC`, agreement was high: e.g. `(40, 1)` `n=19, mean |diff| = 0.0103, rho = 0.933`; `(80, 1)` `n=19, mean |diff| = 0.0150, rho = 0.835`; `(80, 3)` `n=9, mean |diff| = 0.0169, rho = 0.833`; `(40, 3)` had only `n=2` valid pairs (`mean |diff| = 0.0102`).

---

## What Was Shown
1. **The `C_r` and null pipeline is mathematically verified and reproducible:** `C_obs` and `coverage` matched an independent implementation to `< 3e-15`, synthetic rotation/density/wrapping/self-exclusion tests passed, and re-annotation agreement was `rho = 0.83–0.93` where covered.
2. **At the pre-registered primary setting (`r=40, K=3`), `dC` fails both coverage and reliability gates:** Median coverage is `0.000` (only 74/410 images have any covered point, `0.7%` of eligible length) because corneal nerve skeletons consist of relatively few 8-connected components (connected branching trees), so 3 distinct *other* components rarely appear within `40 px`. Within-subject variability dominates (`ICC(1,1) = 0.005`, 95% CI `[-0.183, 0.245]`).
3. **Low subject-level reliability holds across the entire pre-registered `(r, K)` grid:** Even at `r=80, K=1` where median coverage reaches `0.684` (`384/410` images), `ICC(1,1)` of `dC` is only `0.190` (`95% CI [0.062, 0.295]`).

## What Was Not Shown
- **Whether `C_r` (or `A_r`) carries clinical information about diabetic status:** Steps 5 (`clinical`) and 6 (`red-team`) were **not executed** because the pre-registered reliability/coverage gate failed. Diabetic labels were never joined to images or subjects.

## Deviations
1. **Copied `src/xlsx_reader.py` cell-shift bug (Step 1):** `src/xlsx_reader.py` (copied from `proj26`) ignores cell `r` attributes and shifts lab columns left across empty cells. `src/audit.py` used a reference-aware XML parser for `Healthy`/lab aggregate checks; `Filename`, `Set ID`, `Subject ID`, `Image ID`, and `Healthy` were unaffected (0 mismatches).
2. **Synthetic raw-`C` tolerance `xfail` (Step 2):** `test_random_short_segments_raw_C` failed the PREREG `< 0.35` expectation (`C_obs = 0.5298` at `K=3`, matching the analytical `E[|1/3 sum_1^3 e^{i*alpha}|] ~ 0.526` for 3 random vectors) while `|dC| = 0.0511 < 0.1` passed. Marked `xfail` without changing the PREREG threshold.
3. **Step 3 `null_mean_C` Monte Carlo variance (Step 3):** Under independent RNG draw order with `n_null = 200`, 34/180 verification rows exceeded `0.02` on `null_mean_C` (max `0.333`, including 5 NaN mismatches where `null_n_valid` was `0–5/200`). Matching RNG draw order on the 4 worst-case images gave `< 1e-12` difference across all 36 rows and code review found zero bugs, so Step 4 proceeded with this logged deviation.
4. **Gate stopped the study before Steps 5–6:** Per PREREG, `clinical` and `redteam` were not run after `results/gate.json` recorded `"pass": false`.
