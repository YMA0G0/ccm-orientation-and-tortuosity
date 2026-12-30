# Stage 4 Preregistration — Controlled Orientation-Bundle Utility Audit

**Date:** 2026-12-29  
**Directory:** `stage4_controlled_bundle_audit/`  
**Python Environment:** `python` (PyTorch `2.14.0+cu130`, `NVIDIA GeForce RTX 3050 6GB Laptop GPU`)

---

## 1. Research Question

Does explicit orientation-bundle processing (`B`: orientation-feature augmentation at L0; `C`: one lightweight `SpatialOrientationInteractionBlock` at L2 `96x96`) provide measurable corneal subbasal nerve segmentation improvements beyond:
1. A strong conventional U-Net baseline (`A`, Stage 3 `M0`), and
2. Capacity-matched conventional controls (`B_ctrl` matched to `B`, `C_ctrl` matched to `C`)?

---

## 2. Data Split & Strict No-Test-Access Policy

- **Source manifests:** `r1_connection_ccm/dataset_manifest.csv` merged with `split_manifest.csv` on `subject_id`.
- **Train split:** `split == "train"` — `62` subjects, `271` images.
- **Validation split:** `split == "val"` — `13` subjects, `60` images.
- **Test split:** `split == "test"` — `13` subjects. **STRICTLY UNTOUCHED.** No code in Stage 4 may filter, load, inspect, or evaluate `split == "test"`. All model selection, statistical inference, and mechanism interventions are conducted strictly on `split == "val"`.

---

## 3. Experimental Arms & Verified Compute Budget

All arms share the `Stage4UNet` architecture (`backbone_widths: [8, 12, 16, 24]`, `K: 12`, `lifting_sigma: 2.5`) implemented in `models.py` and verified in `results/compute_budget.csv`:

| Arm | Description | Params | Param Diff vs Target | MACs | Inf Latency (ms) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|
| `A` | Conventional U-Net baseline (Stage 3 `M0`) | 31,125 | — | 794,345,472 | 4.10 | 208.0 |
| `B` | `A` + Structure-tensor orientation-feature augmentation at L0 | 31,245 | — | 808,501,248 | 5.42 | 243.6 |
| `B_ctrl` | Capacity-matched conventional control for `B` | 31,285 | +0.13% vs `B` | 813,219,840 | 4.55 | 237.3 |
| `C` | `B` + lightweight `SpatialOrientationInteractionBlock` at L2 (`96x96`, `c_bundle_channels: 4`) | 31,511 | — | 803,930,112 | 5.61 | 240.1 |
| `C_ctrl` | Capacity-matched conventional control for `C` | 31,465 | -0.15% vs `C` | 797,294,592 | 3.95 | 211.0 |

*(Note: Stage 3 `M1` NaN failure under FP16 AMP was audited in `audit.py` and `results/audit_m1_and_data.json`: `StructureTensorLifting` `clamp(min=1e-12)` underflows to `0.0` in `float16`, yielding `0/0 = NaN`; `fp16_has_nan: true`, `fp16_nan_frac: 0.6667`, `fp32_has_nan: false`. Stage 4 lifting runs safely in FP32 / numerically stabilized form.)*

---

## 4. Training Protocol (Locked Before Training)

From `configs/default.yaml`:
- **Seeds:** `[42, 43, 44]` (all 5 arms trained across all 3 seeds = 15 runs; all seeds preserved)
- **Image size:** `384 x 384`
- **Batch size:** `2`, **Gradient accumulation steps:** `4` (effective batch size `8`)
- **AMP:** `true`
- **Epochs:** `20`, **Early stopping patience:** `8` (monitored on `val` Dice)
- **Optimizer:** AdamW, `lr: 2.0e-3`, `weight_decay: 1.0e-4`
- **Loss:** `BCEDiceLoss`
- **Binarization threshold:** `0.5`

---

## 5. Evaluation & Statistical Criteria

- **Primary unit of analysis:** Subject-level averages on `split == "val"` (`13` subjects, `60` images), averaged across the 3 seeds (`42, 43, 44`).
- **Metrics:** `dice`, `cldice`, `precision`, `recall`, `centerline_recall`, `excess_components`, plus false-positive rate.
- **Paired comparisons:** `B - A`, `C - A`, `C - B`, `B - B_ctrl`, `C - C_ctrl` using subject-level paired bootstrap (`n_boot = 1000`, `seed = 2026`).
- **Decision Rule:**
  - `min_meaningful_dice_gain = +0.005` AND `95%` subject-level bootstrap CI lower bound `> 0`.
  - **GO:** Orientation-bundle arm (`B` or `C`) exceeds both `A` and its capacity-matched control (`B_ctrl` or `C_ctrl`) by at least `+0.005` Dice with 95% subject bootstrap CI strictly `> 0`, AND mechanism interventions (`disable`, `shuffle`, `noise`) degrade performance relative to intact inference.
  - **NO-GO:** Orientation-bundle arms fail to beat `A` or their capacity-matched controls (`B_ctrl` / `C_ctrl`) meaningfully, or mechanism interventions show no degradation / improvement when disabled.
  - **INCONCLUSIVE:** Mixed or borderline effects where point estimates exceed `+0.005` but 95% CIs include `0`, or control/intervention checks are ambiguous.

---

## 6. Mechanism Interventions

On trained checkpoints of `B` and `C` (validation set, all 3 seeds):
- `disable`: zero out / bypass the orientation-bundle representation
- `shuffle`: permute orientation channels
- `noise`: inject Gaussian noise into orientation representation (`noise_seed = 2026`)
