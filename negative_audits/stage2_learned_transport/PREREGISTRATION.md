# Stage 2 Pre-Registration

**Timestamp**: 2026-12-29T11:42:00+02:00  
**Target Directory**: `stage2_learned_transport/`

1. **Primary Hypothesis**: Image-conditioned $SO(2)$ parallel transport (`S2`) improves subject-level CCM nerve segmentation Dice over parameter-matched conventional learned aggregation (`S3`).
2. **Primary Endpoint**: Subject-level Dice score on the `13` held-out test subjects (`79` images), averaged across seeds `42, 43, 44` per subject. Secondary endpoints: `clDice`, precision, recall, centerline recall, excess connected components (`n_pred - n_gt`), parameter count, MACs/FLOPs proxy, inference latency, and peak GPU VRAM.
3. **Primary Comparison**: `S2` (Learned connection transport) vs `S3` (Parameter-matched learned aggregation): $\Delta_s = \mathrm{Dice}_{S2,s} - \mathrm{Dice}_{S3,s}$.
4. **Secondary Comparisons**: `S2` vs `S0` (standard aggregation), `S2` vs `S1` (fixed geometric transport), `S2` vs `S4` (inference-time spatially shuffled connection on trained `S2`), `S2` vs `S5` (inference-time identity transport $U=I$ on trained `S2`).
5. **Training Budget**: `25` epochs per arm/seed, `384x384` full resolution, `batch_size=2`, `grad_accum_steps=4` (effective batch `8`), AMP enabled, `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, loss `BCEWithLogits + SoftDice`, early stopping patience `10` on `val Dice`, checkpoint selected by highest `val Dice`.
6. **Seed List**: `[42, 43, 44]` (all seeds preserved, including any collapsed runs).
7. **Statistical Analysis**: Subject-level paired difference $\Delta_s$ (`13` test subjects), mean, median, 95% subject-level cluster bootstrap CI (`1,000` resamples, `seed=2026`), number of subjects improved, per-seed results, and leave-one-subject-out (LOSO) sensitivity.
8. **Decision Gates**:
   - **Gate A (Numerical validity)**: All Stage 2 transport/gauge/gradient tests pass declared tolerances (`< 1e-5` float64 / `< 1e-3` float32).
   - **Gate B (Task utility)**: `S2` improves over `S3` on subject-level Dice with 95% bootstrap CI excluding zero.
   - **Gate C (Mechanism evidence)**: Inference-time `S5` (identity) and `S4` (shuffled) degrade `S2`, connection is not consistently collapsed (`norm_rms > 1e-3`), and gain is not explained by capacity alone.
   - **Gate D (Robustness)**: Consistency across seeds `42, 43, 44` and subjects (LOSO).
9. **Failure Criteria**: `S2` fails to beat `S3` with CI > 0, or `S4`/`S5` do not degrade `S2` (transport unused), or connection collapses across seeds.
10. **Allowed Hyperparameter Changes**: Only on train/val during Phase 2–3 before locking `config.yaml`; zero changes after inspecting test results.
11. **Test-Set Access Policy**: Test set (`13` subjects, `79` images) is untouched during Phases 0–4 and evaluated **once** in Phase 5 after all checkpoints are locked.
