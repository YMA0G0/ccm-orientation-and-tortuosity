# Stage 2 — Image-Conditioned Learned Transport Report

**Final Verdict**: **NO-GO — No demonstrated advantage over matched conventional aggregation**

---

## 1. Gate Verdicts
- **Gate A (Numerical validity) — PASS**: All Stage 2 `TransportAggregationLayer` and `Stage2SegNet` tests passed ([results/numerical_tests.json](results/numerical_tests.json)): identity (`0.0`), reversal (`0.0`), composition (`0.0`), pure-gauge holonomy (`5.82e-06`), $SO(2)$ gauge covariance (`8.88e-16`), scalar-channel invariance (`0.0`), finite-difference gradient agreement (`8.51e-09`), and non-zero connection gradients (`0.0336`).
- **Gate B (Task utility) — FAIL**: On the primary comparison (`S2 - S3` subject-level Dice across `13` held-out test subjects), `mean_diff = +0.000014` (`95% CI [-0.001045, +0.000812]`), `clDice = 0.924774` vs `0.924825`. All 13 LOSO 95% CIs include zero (`mean` range `[-0.000162, +0.000425]`).
- **Gate C (Mechanism evidence) — MIXED / POSITIVE FOR S2 vs S4/S5**: Removing transport (`S5`: `S2 - S5 = +0.001032`, `95% CI [0.000251, 0.001757]`, 11/13 subjects) and shuffling `A` (`S4`: `S2 - S4 = +0.000858`, `95% CI [0.000256, 0.001448]`, 11/13 subjects) both slightly degrade `S2`, and `S2` beats `S0` (`+0.000719`, `95% CI [0.000228, 0.001176]`). None of the 3 `S2` seeds collapsed (`conn_rms`: `1.539, 0.421, 0.400`). However, this mechanism does **not** outperform parameter-matched conventional aggregation `S3`.
- **Gate D (Robustness) — PASS FOR SEGMENTATION, VARIABLE FOR CONNECTION SCALE**: Segmentation Dice is stable across all 3 seeds (`S2`: `0.8472, 0.8466, 0.8464`; `S3`: `0.8469, 0.8472, 0.8460`), while `S2` connection RMS varies ~`3.8x` between seed `42` (`1.539`) and seeds `43/44` (`0.421, 0.400`).

---

## 2. Measured Results

### Compute Budget (`384x384`, RTX 3050 6GB, [results/compute_budget.csv](results/compute_budget.csv))
| Arm | Parameters | MACs (`384x384`) | Inference Latency (ms) | Peak Inf VRAM (MB) | Smoke Train Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `S0` | 482,589 | 5.865 G | 13.39 | 80.7 | — |
| `S1` | 482,589 | 5.865 G | 16.42 | 80.7 | — |
| `S2` | 485,359 | 6.269 G | 17.49 | 80.7 | 722.5 |
| `S3` | 485,057 | 6.233 G | 10.14 | 80.7 | — |

*(Parameter discrepancy `S2` vs `S3`: `302` params = `0.06%`; MACs discrepancy: `0.56%`.)*

### Held-Out Test Results (`13` Subjects, `79` Images, 3-Seed Mean, [results/seed_metrics.csv](results/seed_metrics.csv))
| Arm | Description | Dice | clDice | Precision | Recall | Centerline Recall | Excess Comp. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `S0` | Standard aggregation ($U=I$) | 0.846001 | 0.924347 | 0.853683 | 0.840733 | 0.918480 | 21.58 |
| `S1` | Fixed geometric transport | 0.846480 | 0.925031 | 0.854416 | 0.840927 | 0.918705 | 21.00 |
| `S2` | Learned connection transport | **0.846721** | 0.924774 | 0.850224 | **0.845520** | **0.921629** | **20.80** |
| `S3` | Parameter-matched conv agg | 0.846707 | **0.924825** | 0.854879 | 0.841014 | 0.918791 | 22.23 |
| `S4` | `S2` + shuffled connection (inf) | 0.845863 | 0.923990 | 0.856009 | 0.838365 | 0.919119 | 21.86 |
| `S5` | `S2` + identity transport (inf) | 0.845689 | 0.924153 | 0.858384 | 0.835801 | 0.918336 | 20.93 |

### Per-Seed Test Dice (`42 / 43 / 44`)
- `S0`: `0.846778 / 0.846287 / 0.844939`
- `S1`: `0.847238 / 0.846986 / 0.845215`
- `S2`: `0.847167 / 0.846632 / 0.846363`
- `S3`: `0.846911 / 0.847221 / 0.845990`

### Paired Subject-Level Bootstrap CIs (`13` Subjects, [results/bootstrap_ci.csv](results/bootstrap_ci.csv))
| Comparison | Mean Diff | Median Diff | 95% Bootstrap CI | Subjects Improved |
| :--- | ---: | ---: | :---: | :---: |
| **`S2 - S3` (Primary)** | **+0.000014** | +0.000457 | **`[-0.001045, +0.000812]`** | 8 / 13 |
| `S2 - S0` | +0.000719 | +0.000863 | `[+0.000228, +0.001176]` | 9 / 13 |
| `S2 - S1` | +0.000241 | +0.000523 | `[-0.000455, +0.000829]` | 7 / 13 |
| `S2 - S4` (Shuffled) | +0.000858 | +0.000604 | `[+0.000256, +0.001448]` | 11 / 13 |
| `S2 - S5` (Identity) | +0.001032 | +0.000763 | `[+0.000251, +0.001757]` | 11 / 13 |

### Connection Diagnostics (`S2`, [results/connection_diagnostics.csv](results/connection_diagnostics.csv))
- **Seed 42**: `conn_rms = 1.539`, `A_par_rms = 5.128`, `A_norm_rms = 5.277`, `|dtheta| mean = 0.601 rad`, `holonomy mean = 15.58 rad`, `near_id = 7.1%`, `collapsed = False`.
- **Seed 43**: `conn_rms = 0.421`, `A_par_rms = 0.855`, `A_norm_rms = 1.165`, `|dtheta| mean = 0.242 rad`, `holonomy mean = 2.88 rad`, `near_id = 6.4%`, `collapsed = False`.
- **Seed 44**: `conn_rms = 0.400`, `A_par_rms = 0.413`, `A_norm_rms = 0.961`, `|dtheta| mean = 0.212 rad`, `holonomy mean = 1.42 rad`, `near_id = 8.8%`, `collapsed = False`.

---

## 3. Supported Conclusions, Inferences, and Unresolved Hypotheses
- **Supported Conclusions**:
  1. `S2` implements exact $SO(2)$ gauge-covariant transport on vector channels and leaves scalar channels invariant.
  2. Trained `S2` actively uses its connection (`S4` and `S5` degrade `S2` in 11/13 subjects), and no seed collapsed.
  3. `S2` provides **no** Dice or `clDice` advantage over parameter-matched conventional learned aggregation `S3` (`+0.000014`, 95% CI includes zero), while incurring higher inference latency (`17.49 ms` vs `10.14 ms`).
- **Inferences**: With `13` held-out test subjects, uncertainty intervals have width `~0.0018` Dice, so very small effects (`< 0.001` Dice) cannot be resolved; however, any practically meaningful segmentation gain over `S3` is absent at this scale.
- **Unresolved Hypotheses**: Whether multi-layer or multi-scale $SO(2)$ transport (rather than a single final-stage `3x3` transport layer on top of a standard U-Net backbone) would behave differently remains untested.
