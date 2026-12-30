# Stage 3 — CCM-OBNet Experimental Report

**Final Verdict**: **NO-GO — No demonstrated advantage over the appropriate controls (`M6`, `M4`, `M2`, `M0`)**  
*(Note per [DATA_POLICY.md](DATA_POLICY.md): Existing `13` test subjects / `79` images are **exploratory only**.)*

---

## 1. Gate-by-Gate Verdict
- **Gate A (Representation validity) — PASS**: Orientation Score (`sigma=2.5`, $K=12$) preserves bimodal peaks at crossings (`2nd-peak ratio = 0.6941` vs `0.6261` on single fibers) where structure tensor coherence drops (`0.5219 -> 0.4539`) ([orientation_audit/REPORT.md](orientation_audit/REPORT.md)).
- **Gate B (Implementation validity) — PASS**: `tests/test_stage3_geometry.py` passed ([results/geometry_tests.json](results/geometry_tests.json)): lifting 90° shift MAE `3.93e-07`, bundle 90° shift MAE `4.34e-07`, synthetic crossing peak-to-valley `4.858 / 0.912 = 5.33x`, finite gradients.
- **Gate C (Task utility, `M3` vs `M6`) — FAIL**: `M3` (`Dice = 0.7962`, `clDice = 0.8786`) **underperforms** parameter-matched `M6` (`Dice = 0.8223`, `clDice = 0.9017`): paired difference `M3 - M6 = -0.026033` (`95% CI [-0.031795, -0.020335]`, `0/13` subjects improved).
- **Gate D (Representation-specific mechanism) — MIXED / FAILS AGAINST 2D CONTROLS**: `M3` outperforms orientation-shuffled `M5` (`+0.03575`, `13/13` subjects) and exhibits higher attention entropy at crossings (`0.63–0.82`) than single fibers (`0.50–0.75`), confirming it uses the orientation axis. However, `M3` is beaten by `M2` (`-0.01573`), `M4` (`-0.02739`), and `M0` (`-0.03430`) in `0/13` subjects.
- **Gate E (Robustness) — PASS FOR CONVERGENCE OF M0/M2/M3/M4/M5/M6, FAIL FOR M1**: `M1` (Structure Tensor U-Net) diverged to `NaN` in fp16 AMP (`1e-12` underflow in `disc` denominator) across all 3 seeds (`Dice = 0.0000`).

---

## 2. Measured Results

### Architecture & Compute Budget ([results/compute_budget.csv](results/compute_budget.csv))
- `M3` (`widths=[8, 12, 16, 24]`, $K=12$): `22,065` params, `2.246G` MACs, `71.33 ms` inf latency, `426.2 MB` inf VRAM, `2605.2 MB` smoke train peak VRAM (`~56.9 s/epoch`).
- `M6` (`widths=[6, 10, 14, 20]`): `22,203` params (`+0.63%` vs `M3`), `0.510G` MACs (`4.4x` fewer), `4.10 ms` inf latency (`17.4x` faster), `25.3 MB` inf VRAM (`~3.0 s/epoch`).

### Exploratory Test Set Results (`13` Subjects, `79` Images, 3-Seed Mean, [results/seed_metrics.csv](results/seed_metrics.csv))
| Arm | Description | Params | Dice | clDice | Precision | Recall | Centerline Recall | Excess Comp. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0` | Standard 2D U-Net | 31,125 | **0.8305** | **0.9096** | **0.8370** | **0.8274** | **0.8992** | 31.22 |
| `M1` | Structure Tensor U-Net | 31,341 | 0.0000* | 0.0000* | 1.0000* | 0.0000* | 0.0000* | -5.13* |
| `M2` | Orientation Concatenation | 31,989 | 0.8120 | 0.8925 | 0.8307 | 0.7972 | 0.8674 | 36.17 |
| `M3` | **CCM-OBNet** | 22,065 | 0.7962 | 0.8786 | 0.8171 | 0.7793 | 0.8440 | **28.09** |
| `M4` | Early Orientation Pooling | 31,197 | 0.8236 | 0.9028 | 0.8323 | 0.8179 | 0.8930 | 33.99 |
| `M5` | Orientation-Shuffled `M3` | 22,065 | 0.7605 | 0.8414 | 0.7870 | 0.7387 | 0.7909 | 43.60 |
| `M6` | Matched 2D U-Net | 22,203 | 0.8223 | 0.9017 | 0.8288 | 0.8197 | 0.8911 | 37.03 |

*\*`M1` diverged to `NaN` in fp16 AMP across all 3 seeds.*

### Paired Subject-Level Exploratory Differences ([results/paired_differences.csv](results/paired_differences.csv))
- `M3 - M6`: **`-0.026033`** (`95% CI [-0.031795, -0.020335]`, `0/13` improved)
- `M3 - M0`: `-0.034302` (`[-0.040073, -0.028720]`, `0/13` improved)
- `M3 - M4`: `-0.027386` (`[-0.032663, -0.022392]`, `0/13` improved)
- `M3 - M2`: `-0.015727` (`[-0.019840, -0.011780]`, `0/13` improved)
- `M3 - M5`: `+0.035751` (`[+0.030381, +0.040737]`, `13/13` improved)

### Region-Specific `M3` vs `M6` Dice ([results/region_metrics.csv](results/region_metrics.csv))
| Region | `M3` Dice | `M6` Dice | `M3 - M6` |
| :--- | ---: | ---: | ---: |
| `all` | 0.7962 | 0.8223 | -0.02603 |
| `high_entropy` | 0.6943 | 0.7381 | -0.04382 |
| `low_coherence` | 0.6332 | 0.6864 | -0.05321 |
| `low_contrast` | 0.3328 | 0.3798 | -0.04692 |
| `crossings_junctions` | 0.8601 | 0.8963 | -0.03615 |
| `high_curvature` | 0.7744 | 0.8273 | -0.05291 |

---

## 3. Supported Conclusions, Inferences, and Unresolved Hypotheses
- **Supported**: Fixed analytic Orientation Scores preserve multi-orientation peaks at crossings (`sigma=2.5`, $K=12$), and `M3` preserves 90° shift-equivariance (`4.34e-07`) and uses orientation correspondence (`M3 > M5` by `+0.0358` Dice, and fewer excess components `28.09` vs `M6` `37.03`). However, at equal parameter count (`~22k`), `M3` is strictly outperformed in Dice and `clDice` by `M6`, `M4`, `M2`, and `M0` across all regions.
- **Inferences**: Distributing a small `22k` parameter budget across `K=12` orientation bins with fixed initial quadrature filters restricts spatial representation capacity compared with unconstrained 2D spatial filters in `M6` / `M0`.
- **Unresolved Hypotheses**: Whether a larger-capacity `CCM-OBNet` with learnable lifting filters (validated on an independent external cohort) or fp32 `StructureTensorLifting` (`M1`) would narrow the gap remains untested.
