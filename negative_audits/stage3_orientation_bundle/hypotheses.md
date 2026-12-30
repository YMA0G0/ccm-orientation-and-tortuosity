# Stage 3 Hypotheses

- **H1 (Primary)**: `M3` (CCM-OBNet) achieves higher subject-level Dice than `M6` (parameter-matched conventional 2D U-Net).
- **H2 (Mechanism)**: `M3` outperforms `M2` (orientation concatenation), `M4` (early orientation pooling), and `M5` (shuffled orientation channels).
- **H3 (Region-Specific)**: `M3` provides its largest relative gain over `M6` in high-entropy, low-coherence, and crossing/junction regions.
- **H0 (Null)**: `M3` provides no advantage over `M6`, or any gain is matched by `M2`/`M4` without explicit orientation-bundle interactions.
