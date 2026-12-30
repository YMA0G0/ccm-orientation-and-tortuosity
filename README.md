# ccm-orientation-and-tortuosity

A transparent computational imaging research record on corneal confocal microscopy (CCM) nerve tortuosity rotation stability, preregistered local neighbour-orientation coherence ($C_r$), and controlled negative-result audits of orientation-aware CNN operators.

> **Scientific Positioning:** This repository preserves **both** validated geometric measurement results and **failed / `NO-GO` experimental gates**. It does **not** claim that orientation or tortuosity methods improve medical diagnosis.

## Overview & Research Question

1. **Tortuosity Rotation Stability (`tortuosity_rotation/`):** How stable are `arc_chord_ratio`, `mean_abs_curvature`, and `turning_angle_per_length` under exact ($90^\circ, 180^\circ, 270^\circ$) and interpolated ($15^\circ$–$75^\circ$) rotations of corneal nerve masks?
2. **Preregistered Local Neighbour-Orientation Coherence (`coherence_gate/`):** Does local neighbour-orientation coherence $C_r$ (null-subtracted $dC_r$) achieve sufficient coverage and subject-level reliability (`ICC(1,1) >= 0.5`, `median coverage >= 0.50`) to warrant downstream clinical testing?
3. **Orientation-Aware & Rank-Domain CNN Audits (`negative_audits/`):** Do learned transport, orientation bundles, or local rank-domain operators outperform parameter-matched 2D U-Nets and simple contrast augmentation (`A_aug`)?

## Mathematical Definitions & Pipeline Architecture

- **Spline-Based Tortuosity (`tortuosity_rotation/src/metrics.py`):** Skeletonized branches (`>= 20 px`) are fit with cubic B-splines (`s = 4.0 * N`), evaluating `arc_chord_ratio`, `mean_abs_curvature` ($|\kappa|$), and Gaussian-smoothed `turning_angle_per_length`. Reliability is measured via two-way random-effects `ICC(2,1)` with 1,000-iteration subject-cluster bootstrap (`88` unique `(Set ID, Subject ID)` participants).
- **Neighbour-Orientation Coherence (`coherence_gate/PREREG.md`):** For eligible skeleton sample $p$ and $K$ nearest distinct other components within radius $r$:
  $$C_r(p) = \frac{\left|\sum_{q \in N_K(p)} w_q e^{2i(\theta_q - \theta_p)}\right|}{\sum_{q \in N_K(p)} w_q} = \frac{\left|e^{-2i\theta_p}\sum_{q \in N_K(p)} w_q e^{2i\theta_q}\right|}{\sum_{q \in N_K(p)} w_q} = \frac{\left|\sum_{q \in N_K(p)} w_q e^{2i\theta_q}\right|}{\sum_{q \in N_K(p)} w_q}, \qquad dC_r = C_r(\text{image}) - \mathbb{E}_{\text{null}}[C_r]$$
  **Mathematical audit note:** Because $|e^{-2i\theta_p}| = 1$, the central orientation $\theta_p$ cancels in the magnitude. Thus $C_r(p)$ measures **neighbour-orientation concentration** (resultant length of the neighbours themselves), **not** alignment with the central orientation $\theta_p$ (which is captured by the secondary alignment metric $A_r(p) = \operatorname{Re}(\sum w_q e^{2i(\theta_q - \theta_p)}) / \sum w_q$).

## Results & Rotation Stability

### 1. Tortuosity Rotation Stability (`SUPPORTED`, descriptive — `410` CCM-Seg masks, `88` subjects)
| Metric | `ICC(2,1)` (All Angles) | 95% Subject-Bootstrap CI | SD Ratio |
|---|---:|---|---:|
| `arc_chord_ratio` | `0.490` | `[0.413, 0.908]` | `1.306` |
| `mean_abs_curvature` | **`0.978`** | `[0.970, 0.982]` | **`0.181`** |
| `turning_angle_per_length` | **`0.975`** | `[0.967, 0.979]` | **`0.174`** |

- **Finding:** Spline curvature and turning-angle per length are rotation-stable across `0°–270°`, whereas `arc_chord_ratio` is unstable on near-loop U-shaped segments (`tortuosity_rotation/REPORT.md`). **Caveat:** Rotation stability measures numerical/geometric consistency under image rotation; it does **not** establish biological or clinical validity.

### 2. Preregistered `C_r` Coherence Gate (`NOT SUPPORTED` — Stopped at Step 4 Gate)
- Pre-registered in `coherence_gate/PREREG.md` (`sha256: dc2727b749098e6dc0df49774202c7350efee0a7daaeaf986344b5d1b1e1dfd9`) before computing $C_r$ on real data. **Provenance caveat:** `prereg_sha256.txt` proves file identity, **not** an independent external historical timestamp (only local git commit timestamps exist).
- **Independent Verification (`Step 3`):** `C_obs` and `coverage` matched an independent implementation to `< 3e-15`.
- **Gate Result (`r=40, K=3, dC` — `coherence_gate/results/gate.json`):**
  - `ICC(1,1) = 0.0052` (95% CI `[-0.1829, 0.2451]`, threshold `>= 0.50`) -> **FAIL**
  - Median coverage `= 0.0000` (`74/410` images covered, threshold `>= 0.50`) -> **FAIL**
  - Clinical diabetic-status steps (Steps 5–6) were **NOT RUN** per preregistration.

### 3. Failed Hypotheses & Negative Audits (`NO-GO` — `negative_audits/`)
- **Gate 2b (Curvature-Steered CNN):** `estimated_supervised` beat `zero` in only `2/5` seeds (`+0.0016` vs `oracle +0.0322`, `4.95%` of oracle gain) -> **FAIL**.
- **Stage 2 (Learned Transport):** `S2 - S3` Dice `+0.000014` (`95% CI [-0.001045, +0.000812]`) -> **NO-GO**.
- **Stage 3 (Orientation Bundle `CCM-OBNet`):** `M3 - M6 = -0.026033` (`[-0.031795, -0.020335]`, `0/13` subjects improved) -> **NO-GO**.
- **Stage 4 (Controlled Bundle Audit):** Neither `B` (`+0.00104`) nor `C` (`-0.00015`) met the `+0.005` Dice gate -> **NO-GO**.
- **Stage 5 / Contrast Generalization / Data Efficiency:** Rank-domain operator `B` failed against train-time contrast augmentation `A_aug` on unseen shifts (`-0.001056 [-0.005581, +0.003506]`) and at all data fractions (`10%`: `-0.009817`) -> **FAIL**.

## Reproducibility & Tests

Synthetic unit tests run **without** downloading `CCM-Seg`:
```bash
git clone https://github.com/YMA0G0/ccm-orientation-and-tortuosity.git
cd ccm-orientation-and-tortuosity
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy pandas scikit-image matplotlib pyyaml pytest

# Synthetic curve validation (3 passed)
(cd tortuosity_rotation && pytest -v tests/test_synthetic_curves.py)

# Coherence metric & null-model tests (8 passed, 1 expected xfailed)
(cd coherence_gate && pytest -v tests/test_coherence.py)
```

To reproduce full dataset analyses, download `CCM-Seg` from Zenodo (`10.5281/zenodo.18779434`) and set `dataset_dir` in `tortuosity_rotation/config.yaml` or `coherence_gate/config.yaml`.

## Data Availability & Attribution

- **CCM-Seg Dataset:** Raw images and clinical tables are **not** redistributed in this repository. They are publicly available under **CC-BY-4.0** at Zenodo record `18779434` (`https://doi.org/10.5281/zenodo.18779434`).
- **Required Citation:** Qiao, Q., Cao, J. & Hou, X. *An Annotated Corneal Confocal Microscopy Dataset for Nerve Segmentation and Clinical Characterization.* Sci Data (2026). `https://doi.org/10.1038/s41597-026-07418-6`.
- All code and analysis scripts in this repository are original work by Youssef Magdy; `tortuosity_rotation/results/plot_*.png` are aggregate plots derived from `CCM-Seg`.

## License

Original source code and documentation are licensed under the MIT License ([LICENSE](LICENSE)). `CCM-Seg` remains under **CC-BY-4.0** by its original authors.
