# Stage 1: Structural Curvature Recovery — Experimental Report

**Git Commit**: `f03331017e8fad99790128fea394883be88ab0f6`  
**Config**: [configs/default.yaml](configs/default.yaml) (`N=8`, `M=5`, `kmax=0.08`, `L=8.0`, `Q=11`, `T=2`, `lambda_V=1.0`, `mu=1.0`, `beta=5.0`)  
**Splits**: `train` (`240` images, `seed=1000`), `val` (`60` images, `seed=2000`), `test` (`120` images, `seed=3000`); training seeds `[42, 43, 44]`.

---

## 1. Symmetry & Numerical Verification (`tests/test_stage1.py`)
All 9 unit tests passed before training (`1.88 s` / `10.81 s`):
- Candidate-set symmetry (`K = -K`), even path kernel (`w(s) = w(-s)`, $\sum w = 1$), $\pi$-periodicity of $u(x, \theta)$, $\pi$-anti-periodicity of $\kappa(x, \theta)$ (B0–B5, `< 1e-5`), exact trajectory reversal $\gamma_{-k}^{\tau p}(s) = \tau\gamma_k^p(-s)$ (`< 1e-12`), $\alpha_j^p$ normalization, zero fallback on invalid candidates (`100%` finite, `0` when `u=0`), extreme-score softmax stability, analytic vs finite-difference curvature (`< 1e-4`), 90° equivariance of `StructuralSupportModel` (`max err = 1.0729e-06`), and interior translation equivariance (`max err = 1.0332e-02`, residual from global `GroupNorm` over shifted border).

---

## 2. Main Test Set Results (`n_test = 120`, 3 Seeds: `42, 43, 44`)

### Mean Across 3 Seeds (`results/test_b0_b5.csv`)
| Condition | Description | MAE | RMSE | Pearson $r$ | Sign Acc | Low $|\kappa^*|$ MAE | High $|\kappa^*|$ MAE | Zero Fallback % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0** | Initial estimate ($T=0$) | 0.019986 | 0.030862 | 0.4199 | 0.5984 | 0.011613 | 0.036324 | 11.83% |
| **B1** | Full refinement ($T=2$) | **0.019956** | **0.030816** | 0.4215 | 0.6025 | 0.011597 | **0.036266** | 11.83% |
| **B2** | No variance penalty ($\lambda_V=0$) | 0.020827 | 0.031755 | 0.3811 | 0.5983 | 0.011770 | 0.038499 | 11.83% |
| **B3** | No consistency penalty ($\mu=0$) | 0.019986 | 0.030862 | 0.4199 | 0.5984 | 0.011613 | 0.036324 | 11.83% |
| **B4** | Matched spatial smoothing ($\sigma=4.0$) | 0.020253 | 0.031171 | **0.5456** | **0.7793** | **0.008649** | 0.042896 | 11.83% |
| **B5** | Fixed-path orientation gradient | 0.033319 | 0.051517 | 0.4086 | 0.7422 | 0.031068 | 0.037711 | 0.00% |

### Per-Seed Test MAE (`42 / 43 / 44`)
- `B0`: `0.014227 / 0.023309 / 0.022423`
- `B1`: `0.014192 / 0.023276 / 0.022399`
- `B4`: `0.018717 / 0.021086 / 0.020955`
- `B5`: `0.019930 / 0.047430 / 0.032597`

### Paired Differences (`B1 - Other`, `results/paired_diffs.json`)
- `B1 - B0`: **`-0.000030`**, 95% CI `[-0.000044, -0.000016]` (consistent across all 3 seeds, very small magnitude)
- `B1 - B2`: `-0.000871`, 95% CI `[-0.002231, +0.000489]`
- `B1 - B3`: `-0.000030`, 95% CI `[-0.000044, -0.000016]`
- `B1 - B4`: `-0.000297`, 95% CI `[-0.009441, +0.008847]` (**crosses zero; B4 beats B1 on 2/3 seeds and on $r$ and sign accuracy**)
- `B1 - B5`: `-0.013363`, 95% CI `[-0.037230, +0.010505]` (B1 beats B5 on all 3 seeds, wide 3-seed $t$-CI)

### Stratified & Stress-Test MAE (Seed 42 / 43 / 44 Mean for B1 vs B4)
- **Noise** (low $\le 0.20$ vs high $> 0.20$): `B1` `0.01939 / 0.02043`; `B4` `0.02055 / 0.02001`.
- **Contrast** (low $\le 0.65$ vs high $> 0.65$): `B1` `0.02043 / 0.01943`; `B4` `0.02059 / 0.01987`.
- **Occluded**: `B1` `0.01773`; `B4` `0.01732`.
- **Crossings (stress test)**: `B1` `0.02190`; `B4` `0.02177`; `B5` `0.04464`.

---

## 3. Validation Ablations (`seed=42`, `results/val_ablations.csv`)
- `path_length_L`: `4.0 -> 0.01866`, `8.0 -> 0.01344`, `12.0 -> 0.01208` (longer paths reduce MAE).
- `n_refinement_iters`: `0 -> 0.013469`, `1 -> 0.013438`, `2 -> 0.013437`, `4 -> 0.013437` (saturates at $T=2$).
- `lambda_V`: `0.0 -> 0.01501`, `0.5 -> 0.01406`, `1.0 -> 0.01344`, `2.0 -> 0.01301`.
- `beta`: `2.0 -> 0.01682`, `5.0 -> 0.01344`, `10.0 -> 0.01279`.

---

## 4. Computational Cost (`scripts/benchmark.py`)
- **Parameters**: `10,977`
- **Hardware**: NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)
- **Step time** (`128x128`, `batch_size=4`, AMP + per-candidate checkpointing): `725.6 ms/step`
- **Peak VRAM**: `1196.9 MB` (`1.17 GB` < `6 GB`)
- **Training time**: ~`730 s` (`12.2 min`) per 15-epoch seed.

---

## 5. Answers to the 9 Research Questions

1. **Can the support model distinguish the correct curvature candidate?**  
   **INCONCLUSIVE** — On seed `42`, `B1` achieved `r = 0.778`, `sign_acc = 0.862`, `MAE = 0.0142`; however, seeds `43` and `44` converged poorly (`r = 0.236 / 0.250`, `sign_acc = 0.535 / 0.411`, `MAE = 0.0233 / 0.0224`), indicating high optimization sensitivity.
2. **Does the initial estimate recover ground-truth curvature?**  
   **INCONCLUSIVE** — Same seed-dependent behavior (`B0` MAE `0.0142` on seed `42`, `0.0233 / 0.0224` on seeds `43, 44`, mean `0.0200` vs uniform-prior `|kappa*| ~ 0.03`).
3. **Does consistency refinement improve the estimate?**  
   **SUPPORTED (weakly)** — `B1` improved over `B0` on all 3 seeds (`MAE -0.000030`, 95% CI `[-0.000044, -0.000016]`), though the effect size is tiny (`0.15%` relative MAE reduction).
4. **Does it outperform matched smoothing?**  
   **NOT SUPPORTED** — `B1 - B4` MAE difference is `-0.000297` with 95% CI `[-0.009441, +0.008847]` (not significant); `B4` outperformed `B1` on 2/3 seeds and achieved higher mean Pearson $r$ (`0.5456` vs `0.4215`) and sign accuracy (`0.7793` vs `0.6025`).
5. **Does it outperform the fixed-path baseline?**  
   **INCONCLUSIVE** — `B1` had lower MAE than `B5` on all 3 seeds (`0.0200` vs `0.0333`, diff `-0.0134`), but the 3-seed 95% $t$-CI `[-0.0372, +0.0105]` crosses zero due to `B5` variance across seeds, and `B5` achieved higher mean sign accuracy (`0.7422` vs `0.6025`).
6. **How sensitive is it to noise, contrast, and curvature magnitude?**  
   **SUPPORTED (characterized)** — Error is ~`3.1x` higher on high-curvature regions (`0.0363` vs `0.0116` on low curvature) and modestly higher under high noise (`0.0204` vs `0.0194`) and low contrast (`0.0204` vs `0.0194`).
7. **Does it preserve the required symmetry properties?**  
   **SUPPORTED** — All 9 symmetry, trajectory-reversal, $\pi$-periodicity, $\pi$-anti-periodicity (`< 1e-5`), and 90°-equivariance (`1.07e-6`) tests passed.
8. **What is its computational cost?**  
   **SUPPORTED** — `10,977` params, `725.6 ms/step`, `1196.9 MB` peak VRAM (`batch=4`, `128x128`), `~12.2 min` per 15-epoch seed.
9. **Which parts of the original hypothesis are supported, unsupported, or untested?**  
   - **Supported**: Mathematical symmetry/anti-periodicity/equivariance, support variance penalty ($\lambda_V > 0$ beats $\lambda_V=0$), tiny consistent refinement gain ($B1 < B0$), and low VRAM footprint.
   - **Not Supported**: Outperforming matched spatial smoothing (`B4`) — `B4` has higher correlation/sign accuracy and beats `B1` on 2/3 seeds.
   - **Inconclusive**: Reliable curvature recovery across random seeds (`seed=42` succeeds, `43/44` degrade) and statistical superiority over `B5` across 3 seeds.
   - **Untested**: Stage 2 segmentation and real medical images (excluded by design).

---

## 6. Artifact SHA256 Hashes
- `configs/default.yaml`: `ea00d6ad117e344ed7b50ca9a4f33010521a38cba21d5b4465778db2e132e85f`
- `checkpoints/support_seed42.pt`: `2ff5840754e1588a92635be14b4fe18131ff241031a0f15c024dda3a1881defe`
- `checkpoints/support_seed43.pt`: `4ee4493952724324c1884765fe7156fd1fb2bf711d71df874b51b28597afad28`
- `checkpoints/support_seed44.pt`: `9987f289c8c42f124f7ea9dbbcd112e9060f7191f530aae0a2f5f0cd44aa0245`
- `results/test_b0_b5.csv`: `496678feb2b8db858d53cc19fbd054cbfd0a98a19302d831bff483322014e223`
- `results/val_ablations.csv`: `57869313005e729e065b13a2daa749df19785b4ffd3b465c23ad66e68f998d38`
- `results/benchmark.json`: `e3f250d2ee75bd4e0ee0e259ad9a55aada98b2258ad805f2de2d6805c7746288`
- `results/paired_diffs.json`: `529503162f51f08982218a8aef9ec18db3624089825b2dbfd64f8942b4ff82d0`
- `results/plot_b0_b5.png`: `b1b93d7b25254284da99c78f82aebe2cf6d801ac9d252c425ce2fc6f3da109b0`
