# Stage 3 Pre-Registration — CCM-OBNet

1. **Primary Hypothesis**: `M3` (CCM-OBNet preserving $K=12$ orientation channels with spatial-orientation interaction blocks) improves subject-level Dice over `M6` (parameter-matched conventional 2D U-Net, `+0.63%` param difference).
2. **Primary Metric**: Subject-level Dice score. Secondary: `clDice`, precision, recall, centerline recall, excess connected components.
3. **Primary Comparison**: $\Delta_s = \mathrm{Dice}_{M3, s} - \mathrm{Dice}_{M6, s}$.
4. **Secondary Comparisons**: `M3` vs `M2` (orientation concatenation), `M3` vs `M4` (early orientation pooling), `M3` vs `M1` (structure tensor), `M3` vs `M5` (shuffled orientation), `M3` vs `M0` (standard U-Net).
5. **Region Definitions** (fixed from train/val before test evaluation):
   - High orientation entropy: `OS norm entropy > 0.94` (image-derived)
   - Low ST coherence: `ST coherence < 0.35` (image-derived)
   - Crossings/junctions: `2 px` dilation around skeleton `deg >= 3` (annotation-derived diagnostic)
   - Low contrast: bottom 25% local image std (image-derived)
6. **Training Budget**: `15` epochs, `384x384`, `batch_size=2`, `grad_accum=4`, AMP, `AdamW(lr=2e-3)`, `CosineAnnealingLR`, `BCE + SoftDice`, early stopping patience `6` on `val Dice`, fixed threshold `0.5`.
7. **Seeds**: `[42, 43, 44]` (all preserved).
8. **Test-Access Policy**: Existing `13` test subjects (`79` images) are **exploratory only** (already inspected in R1/Stage 2); evaluated once after all models are locked.
