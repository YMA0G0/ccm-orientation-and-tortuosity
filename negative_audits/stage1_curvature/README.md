# Stage 1: Structural Curvature Recovery on $\Omega \times \mathbb{P}^1$

## Research Question
Can image-conditioned structural support $u(x, \theta) \ge 0$ ($\theta \in [0, \pi)$) identify the local ground-truth curvature $\kappa^*(x, \theta)$ of an unoriented centerline, and does iterative consistency refinement improve curvature estimation beyond the initial estimate ($T=0$) and matched spatial smoothing?

## Repository Structure
- `configs/default.yaml` — Experiment configuration and seeds (`42, 43, 44`).
- `src/geometry.py` — Analytic curves (`line`, `circle`, `sinusoid`, `cubic`), closed-form trajectories $\gamma_k^p(s)$, exact curvature $\kappa^*$.
- `src/data.py` — Synthetic image generator with independent appearance perturbations (contrast, noise, line width, occlusion, distractors, inversion) and separate train/val/test splits.
- `src/model.py` — $\pi$-periodic `StructuralSupportModel` ($10,977$ parameters).
- `src/stage1.py` — Candidate scoring ($m_j, V_j, S_j$), validity masking with zero fallback, and iterative consistency refinement ($\alpha_j^p, C_j^{(t)}$) with anti-periodic $\kappa$ sampling.
- `src/baselines.py` — B4 matched spatial smoothing and B5 fixed-path orientation-gradient estimator (Bekkers et al. 2014 / Duits & Franken 2010).
- `src/metrics.py` — Curvature MAE, RMSE, Pearson $r$, sign accuracy, and paired 95% CIs.
- `tests/test_stage1.py` — 9 symmetry, trajectory, and numerical unit tests.
- `scripts/benchmark.py`, `scripts/train.py`, `scripts/evaluate.py` — Benchmarking, training, and test evaluation + validation ablations.
- `results/` — CSVs, JSONs, and plots.
- `REPORT.md` — Final experimental findings, answers to the 9 questions, and limitations.

## Execution
```bash
python -m pytest -v tests/test_stage1.py
python scripts/benchmark.py
python scripts/train.py
python scripts/evaluate.py
```
