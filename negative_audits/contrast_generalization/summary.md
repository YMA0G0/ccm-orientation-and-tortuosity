# Contrast Generalization Experiment (`A` vs `A_aug` vs `B` on Validation Split)

**Directory:** `contrast_generalization/`  
**Split:** `val` ONLY (`60` images, `13` subjects; `test` untouched).  
**Pre-run Verification (`verify_ab_clean.py`):** `A` matched recorded clean validation Dice (`max_diff = 0.00e+00`) and `B` matched `stage5_rank_domain_operator` checkpoints (`diff <= 6.26e-13`) across all 3 seeds (`42, 43, 44`).

---

## 1. Per-Test Results (Subject-Level, `13` Subjects × `3` Seeds)

| Arm | Test | Dice | clDice | Precision | Recall |
|---|---|---:|---:|---:|---:|
| `A` | `1_clean` | 0.826857 | 0.903360 | 0.8168 | 0.8424 |
| `A` | `2_s_curve` | 0.787474 | 0.853426 | 0.7462 | 0.8444 |
| `A` | `3_mult_illum` | 0.817061 | 0.892498 | 0.8031 | 0.8380 |
| `A` | `4_add_illum` | 0.813582 | 0.886428 | 0.7880 | 0.8489 |
| `A` | `5_vignetting` | 0.818813 | 0.892614 | 0.8008 | 0.8437 |
| `A` | `6_local_contrast` | 0.807271 | 0.877815 | 0.7885 | 0.8341 |
| `A_aug` | `1_clean` | 0.825107 | 0.901856 | 0.8178 | 0.8379 |
| `A_aug` | `2_s_curve` | 0.812922 | 0.888614 | 0.7955 | 0.8384 |
| `A_aug` | `3_mult_illum` | 0.818218 | 0.895562 | 0.8133 | 0.8291 |
| `A_aug` | `4_add_illum` | 0.817690 | 0.893228 | 0.8036 | 0.8388 |
| `A_aug` | `5_vignetting` | 0.820954 | 0.897707 | 0.8190 | 0.8283 |
| `A_aug` | `6_local_contrast` | 0.815845 | 0.890690 | 0.8086 | 0.8296 |
| `B` | `1_clean` | 0.819103 | 0.896796 | 0.8193 | 0.8242 |
| `B` | `2_s_curve` | 0.819103 | 0.896796 | 0.8193 | 0.8242 |
| `B` | `3_mult_illum` | 0.815302 | 0.892848 | 0.8065 | 0.8299 |
| `B` | `4_add_illum` | 0.816846 | 0.895613 | 0.8088 | 0.8314 |
| `B` | `5_vignetting` | 0.818641 | 0.896250 | 0.8094 | 0.8339 |
| `B` | `6_local_contrast` | 0.817694 | 0.894594 | 0.8058 | 0.8359 |

---

## 2. Primary Metric (Mean across Tests `3..6`) & Paired Bootstrap CIs (`n=13`, `n_boot=1000`, `seed=2026`)

| Scope | Comparison | Dice Diff `[95% CI]` | clDice Diff `[95% CI]` |
|---|---|---|---:|
| `primary_3to6` | `B − A_aug` | **`-0.001056`** `[-0.005581, +0.003506]` | `+0.000530` `[-0.004948, +0.005848]` |
| `primary_3to6` | `A_aug − A` | **`+0.003995`** `[+0.001231, +0.006695]` | `+0.006958` `[+0.003629, +0.010239]` |
| `primary_3to6` | `B − A` | `+0.002939` `[-0.002419, +0.008929]` | `+0.007488` `[+0.001392, +0.014077]` |
| `1_clean` | `B − A_aug` | **`-0.006004`** `[-0.009775, -0.001692]` | `-0.005060` `[-0.009937, +0.000428]` |
| `1_clean` | `A_aug − A` | `-0.001750` `[-0.002618, -0.000896]` | `-0.001504` `[-0.002986, +0.000006]` |
| `1_clean` | `B − A` | `-0.007754` `[-0.011851, -0.003346]` | `-0.006564` `[-0.011681, -0.001206]` |

---

## 3. Pre-Set Success Criterion Check

- **Criterion:** `B − A_aug >= +0.01` on Primary Metric (Tests `3..6` Dice) AND `95%` subject-level bootstrap CI excludes zero.
- **Result:** **FAIL.** `B − A_aug = -0.001056 [-0.005581, +0.003506]`. Simple train-time gamma/affine contrast augmentation (`A_aug`) generalizes just as well as `B` on unseen spatially-varying illumination/contrast shifts (`3..6`) while remaining significantly better on `clean` (`+0.006004` Dice over `B`).
