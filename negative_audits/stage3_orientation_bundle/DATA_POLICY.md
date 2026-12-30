# Data and Test-Set Policy (`stage3_orientation_bundle`)

1. **Test Set Status**: The `13` held-out test subjects (`79` images) in `split_manifest.json` were already evaluated in `r1_connection_ccm`, `r1_1_connection_audit`, and `stage2_learned_transport`. Therefore, this test set is **NOT** a fresh confirmatory test set.
2. **Permitted Uses**:
   - `train` (`62` subjects, `271` images): model fitting and representation statistics.
   - `val` (`13` subjects, `60` images): orientation representation audit, scale/bin validation, architecture/hyperparameter selection, and threshold selection.
   - `test` (`13` subjects, `79` images): **exploratory comparison only** after all design choices are locked.
3. **Confirmatory Requirement**: Any confirmatory claim of clinical or generalizable superiority requires an independent external CCM dataset not yet inspected.
4. **Prohibition**: Test metrics were never used to select $K$, filter scales, architecture depth, hyperparameters, or segmentation thresholds.
