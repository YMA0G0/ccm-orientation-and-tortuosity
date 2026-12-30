# Independent Verification Report (Step 3)

## Protocol Compliance
- **Phase A** completed before reading `src/coherence.py`, `src/features.py`, `src/run_features.py`, `results/verification_builder_20.csv`, or `results/metric_builder_report.md`:
  - Read only `PREREG.md`, `config.yaml`, `src/skeleton.py`, `src/spline_metrics.py`, `src/data_index.py`.
  - Implemented `src/verify_independent.py` from `PREREG.md` alone (using `src/skeleton.py::extract_skeleton_segments` and the spline fitting spec from `src/spline_metrics.py`).
  - Executed on the 20 verification images (`sorted(410 annotation filenames)` indexed by `numpy.random.default_rng(42).choice(410, 20, replace=False)`) across `r in {20, 40, 80}`, `K in {1, 3, 5}`, `n_null = 200` draws, writing `results/verification_independent_20.csv` (180 rows).
- **Phase B** executed only after `results/verification_independent_20.csv` was written. `src/labels.py` and `Healthy`/clinical columns were never read.

---

## Numerical Comparison (`verification_independent_20.csv` vs `verification_builder_20.csv`, 180 rows)

| Metric | Valid in both | NaN mismatches | Max \|diff\| | Rows > 0.02 | PREREG Tolerance (<= 0.02) |
|---|---:|---:|---:|---:|---|
| `C_obs` | 66 / 180 | 0 | `2.331468e-15` | 0 | **PASS** |
| `coverage` | 180 / 180 | 0 | `1.554312e-15` | 0 | **PASS** |
| `null_mean_C` | 128 / 180 | 5 | `0.333138` | 29 (+5 NaN) | **FAIL** |
| `A_obs` (sanity) | 66 / 180 | 0 | `1.776357e-15` | 0 | — |
| `null_mean_A` (sanity) | 128 / 180 | 5 | `0.671888` | — | — |
| `dC` (sanity) | 66 / 180 | 0 | `0.039190` | 3 | — |

Primary setting (`r = 40, K = 3`, 20 rows):
- `C_obs`: 3/20 valid in both, 0 NaN mismatches, max `|diff| = 2.220446e-16`
- `coverage`: 20/20 valid in both, 0 NaN mismatches, max `|diff| = 0.0`
- `null_mean_C`: 17/20 valid in both, 0 NaN mismatches, max `|diff| = 0.173411` (`23406.png`), 4 rows `> 0.02`

### Worst-Case Rows
- `C_obs`: `11504.png`, `r=80, K=1`: `ind = 0.6593095218`, `bld = 0.6593095218` (`|diff| = 2.33e-15`)
- `coverage`: `13002.png`, `r=80, K=1`: `ind = 0.8593996938`, `bld = 0.8593996938` (`|diff| = 1.55e-15`)
- `null_mean_C` (finite): `11504.png`, `r=40, K=5`: `ind = 0.245364` (`n_valid=2`), `bld = 0.578503` (`n_valid=1`), `|diff| = 0.333138`
- `null_mean_C` (NaN mismatches, 5 rows):
  - `23102.png`, `r=20, K=5`: `n_valid = 1` (ind) vs `0` (bld)
  - `13404.png`, `r=20, K=5`: `n_valid = 1` (ind) vs `0` (bld)
  - `12708.png`, `r=80, K=5`: `n_valid = 0` (ind) vs `2` (bld)
  - `23901.png`, `r=40, K=5`: `n_valid = 0` (ind) vs `1` (bld)
  - `23406.png`, `r=20, K=3`: `n_valid = 0` (ind) vs `5` (bld)

### Root-Cause Diagnostic for `null_mean_C` Differences
In `src/coherence.py::null_configuration`, random numbers are drawn per configuration as three vectors (`phi` of size `nc`, `ncx` of size `nc`, `ncy` of size `nc`), whereas `src/verify_independent.py` drew `(phi, nx, ny)` per component in a loop. Both are valid independent `U[0, 2pi) x U[0, W) x U[0, H)` draws, but consume the PRNG stream in different order, producing two independent 200-draw Monte Carlo samples.

When `src/verify_independent.py` was tested in a diagnostic run on the 4 worst-case images (`11504.png`, `23004.png`, `22801.png`, `12708.png`) using the exact same vector draw order `(phi, ncx, ncy)`, **all 36 `(filename, r, K)` rows matched `verification_builder_20.csv` to `< 1e-12`**. Thus, the `null_mean_C` discrepancies are **100% Monte Carlo sampling variance** from `n_null = 200` draws (especially severe when `null_n_valid` is small, e.g., 1–40 valid draws out of 200, and still capable of `> 0.02` fluctuations even at `n_valid ~ 185`), not an implementation bug.

---

## Code Review Findings (`src/coherence.py`, `src/features.py`, `src/run_features.py`, `src/data_index.py`)

1. **Self-neighbour / self-component exclusion**: **PASS (no bug)**
   - `src/coherence.py` L187–188 filters `diff_comp = cidx[i] != cidx[j]` before accumulating `Sre, Sim, Sw, cnt`.
   - `src/coherence.py` L223–224 explicitly sets `dmin[np.arange(P), own] = np.inf`.
2. **Edge / r-disk eligibility**: **PASS (no bug)**
   - `_eligible(x, y, r, W, H)` (L130–131) implements `(x >= r) & (x <= (W - 1) - r) & (y >= r) & (y <= (H - 1) - r)`.
   - `p_cand` uses `r_min` (valid since eligibility is nested in `r`), and `covered` requires `elig` (L241), while any sample `q` (eligible or not) is included in `query_pairs(r_max)`.
   - Empty / uncovered edge cases return `C = NaN`, `A = NaN`, `coverage = 0.0` if `eligible_len > 0` else `NaN` (L151–155).
3. **Angle-wrapping (`mod pi` vs `mod 2pi`, `2*theta`)**: **PASS (no bug)**
   - `theta = np.mod(np.arctan2(dy, dx), np.pi)` (L75), `z2 = np.exp(2j * theta)` (L200), `Ap = np.real(s * zp_conj[covered]) / sw` (L256), and null rotation `tn = np.mod(theta + ph, np.pi)` (L306).
4. **Label-leak errors**: **PASS (no bug)**
   - `src/data_index.py` reads only `["Filename", "Set ID", "Subject ID", "Image ID"]` from `Images` and immediately deletes `sheets`.
   - `src/coherence.py`, `src/features.py`, and `src/run_features.py` never import `src/labels.py` or read `Healthy` or any clinical column.
5. **Spline / component retention / toroidal null**: **PASS (no bug)**
   - `fit_segment_spline_tck` matches `src/spline_metrics.py::_fit_segment_spline` (`s_per_point=4.0`, `k=min(3, len(s)-1)`, `per=1 if is_closed else 0`).
   - `mask_to_samples` applies `len(coords) < 4`, `min_segment_length=10.0`, and `min_component_length=20.0` on total spline arc length (`np.bincount(inv, weights=w)`).
   - `null_configuration` rotates about each component's weight-weighted centroid and wraps toroidally `(mod W, mod H)`.

---

## Verdict: **BLOCKED** (Strict PREREG Numerical Gate)

- **Implementation correctness**: **CONFIRMED** (`C_obs` max `|diff| = 2.33e-15`, `coverage` max `|diff| = 1.55e-15`, zero code-review bugs, and `< 1e-12` match on `null_mean_C` when RNG draw order is matched).
- **Reason for BLOCKED**: Under the strict PREREG match criterion (`|null_mean_C_ind - null_mean_C_builder| <= 0.02` for every `(image, r, K)` with an independent null RNG), **34 / 180 rows** fail (29 finite differences `> 0.02`, max `0.333138`; 5 NaN mismatches).
- **Root cause**: Monte Carlo sampling variance of `n_null = 200` draws across independent RNG streams (particularly when `null_n_valid` is 0–40 out of 200, and even up to `n_valid ~ 185`). No code bug exists in `src/coherence.py`, `src/features.py`, `src/run_features.py`, or `src/data_index.py`; proceeding to step 4 requires a logged PREREG deviation (e.g., accepting matched-RNG-order verification for `null_mean_C`, or increasing `n_null`).
