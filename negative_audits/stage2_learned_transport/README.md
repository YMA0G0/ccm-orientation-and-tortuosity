# Stage 2 — Image-Conditioned Learned Transport on the Orientation Bundle

## Overview
Controlled, preregistered evaluation of whether image-conditioned $SO(2)$ parallel transport (`S2`) improves CCM nerve segmentation over parameter-matched conventional learned aggregation (`S3`), fixed geometric transport (`S1`), standard aggregation (`S0`), and inference-time interventions (`S4` spatially shuffled connection, `S5` identity transport $U=I$).

## Representation & Transport
- Feature space: $\rho = \rho_0^{\oplus 8} \oplus \rho_1^{\oplus 4}$ (`8` scalar channels untouched by $SO(2)$ + `4` 2D vector channels rotated by $U_{y\to x} = R(\Delta\theta_{y\to x})$, total `16` channels).
- Path integration: midpoint rule along $3\times 3$ 8-connected offsets: $\Delta\theta_{y\to x} = -\frac{1}{2}(A(y)+A(x))\cdot(x-y)$.

## Reproducible Commands
```bash
# 1. Numerical geometry tests
python -m pytest -v tests/test_stage2_geometry.py

# 2. Compute budget & smoke test
python scripts/smoke_and_budget.py

# 3. Train all arms (S0, S1, S2, S3 x seeds 42, 43, 44)
python scripts/train_all.py

# 4. Locked test evaluation & diagnostics
python scripts/evaluate_stage2.py
```
