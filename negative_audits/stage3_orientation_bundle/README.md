# CCM Orientation-Bundle Network (CCM-OBNet)

Controlled evaluation of `CCM-OBNet` ($M3$) on $\Omega \times \mathbb{RP}^1$ ($K=12$ orientations, $\theta \equiv \theta + \pi$) against `M0` (Standard U-Net), `M1` (Structure Tensor U-Net), `M2` (Orientation Concatenation), `M4` (Early Orientation Pooling), `M5` (Orientation-Shuffled M3), and `M6` (Parameter-Matched Conventional 2D U-Net).

## Reproducible Commands
```bash
# 1. Phase 1 orientation audit (val images)
python -m pytest -v orientation_audit/tests/test_audit.py
python -m orientation_audit.src.audit

# 2. Geometry & synthetic crossing tests
python -m pytest -v tests/test_stage3_geometry.py

# 3. Compute budget & smoke test
python scripts/smoke_and_budget.py

# 4. Train all arms (M0-M6 x seeds 42, 43, 44)
python scripts/train_all.py

# 5. Exploratory evaluation on held-out test subjects
python scripts/evaluate_stage3.py
```
