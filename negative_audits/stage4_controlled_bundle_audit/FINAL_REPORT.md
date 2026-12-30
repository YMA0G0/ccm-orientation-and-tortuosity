# Stage 4 Final Report — Controlled Orientation-Bundle Utility Audit

**Date:** 2026-12-29  
**Workspace:** `stage4_controlled_bundle_audit/`  
**Verdict:** **NO-GO**

---

## 1. Executive Summary & Verdict

We conducted a preregistered, capacity-matched, multi-seed (`[42, 43, 44]`) controlled audit of explicit orientation-bundle representations for corneal subbasal nerve segmentation on the `val` split (`13` subjects, `60` images). The `test` split (`13` subjects) was **never accessed**.

**Decision:** **NO-GO.**  
Neither orientation-bundle arm (`B`: L0 structure-tensor orientation augmentation; `C`: `B` + lightweight `SpatialOrientationInteractionBlock` at L2 `96x96`) achieves the preregistered threshold (`+0.005` Dice with 95% subject-level bootstrap CI strictly `> 0`) against either the conventional U-Net baseline (`A`) or its capacity-matched conventional control (`B_ctrl`, `C_ctrl`). Specifically:
- `B - A`: Dice `+0.00104` (95% CI `[-0.00002, +0.00208]`), clDice `+0.00117` (95% CI `[-0.00041, +0.00266]`).
- `B - B_ctrl`: Dice `+0.00052` (95% CI `[-0.00066, +0.00176]`), clDice `+0.00059` (95% CI `[-0.00117, +0.00214]`).
- `C - A`: Dice `-0.00015` (95% CI `[-0.00110, +0.00085]`), clDice `-0.00110` (95% CI `[-0.00221, +0.00009]`).
- `C - C_ctrl`: Dice `-0.00134` (95% CI `[-0.00257, -0.00024]`), clDice `-0.00261` (95% CI `[-0.00444, -0.00090]`).

---

## 2. Preregistration & Protocol Adherence

- **Preregistration:** Locked in `PREREGISTRATION.md` and `configs/default.yaml` before training; SHA-256 hashes recorded in `PREREGISTRATION_SHA256.txt`.
- **Data split (`results/audit_m1_and_data.json`):** Subject-disjoint split verified (`62` train subjects / `271` images; `13` val subjects / `60` images; `13` test subjects untouched).
- **Training:** All 5 arms × 3 seeds (`15` runs) completed all `20` epochs without NaNs or early-stopping failures (`train.py` exit code `0`).

---

## 3. Stage 3 `M1` NaN Root-Cause Audit

- **MEASURED (`results/audit_m1_and_data.json`):** Running Stage 3 `StructureTensorLifting(sigma=2.5)` on a constant `64x64` patch under `torch.amp.autocast("cuda")` produces `fp16_has_nan: true` (`fp16_nan_frac: 0.6667`), whereas FP32 gives `fp32_has_nan: false`.
- **Cause:** `clamp(min=1e-12)` underflows to `0.0` in `float16` (smallest normal `~6.1e-5`), causing `diff / disc = 0 / 0 = NaN` in `cos2`/`sin2` on uniform regions. Stage 4 lifting runs numerically stabilized in FP32.

---

## 4. Compute & Capacity Matching (`results/compute_budget.csv`)

| Arm | Description | Params | Param Diff | MACs | Inf Latency (ms) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|
| `A` | Conventional U-Net baseline | 31,125 | — | 794,345,472 | 4.10 | 208.0 |
| `B` | `A` + L0 orientation features | 31,245 | — | 808,501,248 | 5.42 | 243.6 |
| `B_ctrl` | Conventional control for `B` | 31,285 | +0.13% vs `B` | 813,219,840 | 4.55 | 237.3 |
| `C` | `B` + L2 orientation interaction | 31,511 | — | 803,930,112 | 5.61 | 240.1 |
| `C_ctrl` | Conventional control for `C` | 31,465 | -0.15% vs `C` | 797,294,592 | 3.95 | 211.0 |

Both controls are matched within `±0.15%` parameter count. Orientation-bundle arms incur higher inference latency (`5.42–5.61 ms` vs `3.95–4.55 ms`) and higher peak VRAM (`240.1–243.6 MB` vs `208.0–237.3 MB`).

---

## 5. Validation Performance (`results/val_summary_by_arm.csv`)

Subject-level means across `13` validation subjects, averaged over seeds `[42, 43, 44]` (seed SD in parentheses for Dice and clDice):

| Arm | Dice (seed SD) | clDice (seed SD) | Precision | Recall | Centerline Recall | Excess Components | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A` | 0.8269 (0.0018) | 0.9034 (0.0026) | 0.8168 | 0.8424 | 0.9095 | 28.56 | 0.01753 |
| `B` | 0.8279 (0.0018) | 0.9045 (0.0021) | 0.8197 | 0.8409 | 0.9094 | 29.20 | 0.01719 |
| `B_ctrl` | 0.8274 (0.0025) | 0.9039 (0.0034) | 0.8184 | 0.8415 | 0.9089 | 30.42 | 0.01732 |
| `C` | 0.8267 (0.0011) | 0.9023 (0.0023) | 0.8192 | 0.8393 | 0.9071 | 32.02 | 0.01722 |
| `C_ctrl` | **0.8280** (0.0010) | **0.9049** (0.0011) | 0.8188 | **0.8426** | **0.9096** | 29.08 | 0.01730 |

---

## 6. Paired Subject-Level Bootstrap Comparisons (`results/val_paired_comparisons.csv`)

`n_boot = 1000`, `seed = 2026`, `n = 13` validation subjects:

| Comparison | Dice Diff [95% CI] | clDice Diff [95% CI] | Excess Comp. Diff [95% CI] |
|---|---|---|---:|
| `B - A` | `+0.00104` `[-0.00002, +0.00208]` | `+0.00117` `[-0.00041, +0.00266]` | `+0.64` `[-0.25, +1.61]` |
| `B - B_ctrl` | `+0.00052` `[-0.00066, +0.00176]` | `+0.00059` `[-0.00117, +0.00214]` | `-1.22` `[-2.37, -0.04]` |
| `C - A` | `-0.00015` `[-0.00110, +0.00085]` | `-0.00110` `[-0.00221, +0.00009]` | `+3.46` `[+2.64, +4.32]` |
| `C - B` | `-0.00119` `[-0.00225, -0.00004]` | `-0.00227` `[-0.00322, -0.00121]` | `+2.82` `[+1.39, +4.18]` |
| `C - C_ctrl` | `-0.00134` `[-0.00257, -0.00024]` | `-0.00261` `[-0.00444, -0.00090]` | `+2.94` `[+1.74, +4.32]` |

---

## 7. Mechanism Interventions (`results/interventions_val.csv`)

Validation set across all 3 seeds (`intact` vs `disable`, `shuffle`, `noise`):

| Arm | Intervention | Dice | Dice Delta vs Intact [95% CI] | clDice | clDice Delta vs Intact |
|---|---|---:|---:|---:|---:|
| `B` | `intact` | 0.8279 | `0.0000` | 0.9045 | `0.0000` |
| `B` | `disable` | 0.7814 | `-0.0465` `[-0.0554, -0.0378]` | 0.8553 | `-0.0493` |
| `B` | `shuffle` | 0.8203 | `-0.0076` `[-0.0116, -0.0033]` | 0.8990 | `-0.0056` |
| `B` | `noise` | 0.7510 | `-0.0769` `[-0.0906, -0.0641]` | 0.8195 | `-0.0851` |
| `C` | `intact` | 0.8267 | `0.0000` | 0.9023 | `0.0000` |
| `C` | `disable` | 0.6786 | `-0.1481` `[-0.1608, -0.1372]` | 0.7528 | `-0.1494` |
| `C` | `shuffle` | 0.8147 | `-0.0120` `[-0.0160, -0.0075]` | 0.8919 | `-0.0104` |
| `C` | `noise` | 0.7065 | `-0.1202` `[-0.1315, -0.1084]` | 0.7722 | `-0.1301` |

Both `B` and `C` experience substantial performance drops under `disable`, `shuffle`, and `noise`, confirming that the trained networks actively depend on the orientation-bundle channels—yet this dependence yields no net segmentation advantage over conventional convolutions (`A`, `B_ctrl`, `C_ctrl`).

---

## 8. Epistemic Separation: MEASURED vs INFERRED vs NOT ESTABLISHED

- **MEASURED:**
  - All parameter counts, MACs, inference latencies, and peak VRAM in `results/compute_budget.csv`.
  - Stage 3 `StructureTensorLifting` FP16 NaN behavior in `results/audit_m1_and_data.json`.
  - Validation metrics (`dice`, `cldice`, `precision`, `recall`, `centerline_recall`, `excess_components`, `fpr`), paired subject-level bootstrap CIs (`n_boot=1000`), and intervention deltas across `13` subjects (`60` images) and `3` seeds (`[42, 43, 44]`).
- **INFERRED:**
  - A strong conventional U-Net (`~31k` params) already extracts local orientation/ridge cues from intensity pixels at `384x384` resolution; adding explicit structure-tensor orientation channels (`B`) or L2 orientation interaction (`C`) substitutes for—rather than complements—conventional convolutional features, and L2 orientation interaction (`C`) slightly degrades topological continuity (`+2.94` to `+3.46` excess components, `-0.0026` clDice vs `C_ctrl`).
- **NOT ESTABLISHED:**
  - Generalization on the held-out `test` split (`13` subjects), which was intentionally left untouched.
  - Whether larger capacity regimes, different datasets, or non-U-Net architectures would exhibit different behavior.

---

## 9. Reproducibility & Artifacts

- Config: `configs/default.yaml`
- Preregistration & hashes: `PREREGISTRATION.md`, `PREREGISTRATION_SHA256.txt`
- Scripts: `audit.py`, `models.py`, `smoke_and_budget.py`, `train.py`, `evaluate.py`
- Logs & Checkpoints: `logs/{arm}_seed{seed}.csv`, `checkpoints/{arm}_seed{seed}.pt`
- Results: `results/audit_m1_and_data.json`, `results/compute_budget.csv`, `results/val_summary_by_arm.csv`, `results/val_per_seed.csv`, `results/val_per_subject.csv`, `results/val_paired_comparisons.csv`, `results/interventions_val.csv`
