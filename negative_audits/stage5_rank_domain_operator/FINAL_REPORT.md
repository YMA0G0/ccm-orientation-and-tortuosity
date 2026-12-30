# Stage 5 Final Report — Learned Local Rank-Domain Operator for Low-Contrast Nerve Segmentation

**Date:** 2026-12-29  
**Directory:** `stage5_rank_domain_operator/`  
**Verdict:** **NO-GO** for the current architectural hypothesis

---

## 1. What Was Implemented

We implemented the local empirical CDF, learned rank-domain operator, and local quantile reconstruction in an isolated directory (`stage5_rank_domain_operator/`), reusing the dataset split (`r1_connection_ccm/`), preprocessing (`384x384`, `[0,1]` grayscale, `CCMSegDataset`), evaluation protocol, and existing trained baseline (`stage4_controlled_bundle_audit/checkpoints/A_seed{42,43,44}.pt`) without modifying or retraining the baseline.

- **Local Empirical CDF (`rank_operator.py: local_cdf_rank`):**
  - Window $W_p$: $15 \times 15$ ($m = 225$), `reflect` padding (radius $7$, so `pad(g(x)) == g(pad(x))` at image boundaries).
  - Vectorized via `F.unfold` in FP32 (never FP16 AMP) to prevent mixed-precision rounding/underflow.
  - Exact tie-inclusive empirical CDF: $\bar{x}(p) = c_{x,p}(x(p)) = \frac{1}{m}\sum_{q \in W_p}\mathbf{1}[x(q) \le x(p)] \in [\frac{1}{225}, 1] \subset (0, 1]$.
- **Learned Rank-Domain Operator (`rank_operator.py: RankDomainOperator`):**
  - Lightweight 3-layer convolutional operator $T_\theta(\bar{x})$ (`hidden_channels=16`, `2,529` params) parameterized as a residual in logit-rank space: $u = \epsilon_u + (1 - \epsilon_u)\sigma(\text{logit}(\bar{x}) + \Delta_\theta(\bar{x}))$ with $\epsilon_u = 10^{-4}$, enforcing $u(p) \in (0, 1]$.
  - Zero-initialized final layer so $T_\theta$ starts at the identity ($u \approx \bar{x}$).
- **Local Quantile Reconstruction (`rank_operator.py: local_quantile`):**
  - Forward pass: exact step quantile $Q_{x,p}(v) = \inf\{t : c_{x,p}(t) \ge v\} = x_{(\lceil v \cdot m - 10^{-5} \rceil)}$ (the `-1e-5` offset prevents float32 `(k/m)*m` rounding from jumping to `k+1`). Preserves $Q_{g \circ x, p}(v) = g(Q_{x,p}(v))$ exactly for all strictly increasing $g$, including nonlinear $g$ and ties.
  - Backward pass wrt $v$: Straight-Through Estimator (STE) using a smooth Gaussian-kernel quantile surrogate ($\tau = 1.5 / m$) over the sorted window intensities (`q_exact.detach() + (q_smooth - q_smooth.detach())`), providing finite, non-zero gradients everywhere on non-constant windows.
- **Controlled Experimental Variants (`models.py: Stage5UNet`):**
  - `A`: Existing baseline `StandardUNet(1, [8, 12, 16, 24])` (`31,125` params), evaluated from existing checkpoints.
  - `B`: Local CDF $\bar{x} \to$ `StandardUNet` (`31,125` params).
  - `C`: Learned rank operator $u = T_\theta(\bar{x}) \to$ `StandardUNet` (`33,654` params).
  - `D`: Learned rank operator + quantile reconstruction $F(x) = Q_{x,p}(u(p)) \to$ `StandardUNet` (`33,654` params).

---

## 2. What Was Mathematically Verified

Before segmentation training, `tests/test_math_and_ops.py` (`results/math_verification.json`) verified on CUDA using non-constant `64x64` images containing repeated intensities, quantized bands, and boundary ties:

| Verification Test | $g_1(t)=2t+10$ (MaxAE / MAE) | $g_2(t)=t^2$ (MaxAE / MAE) | $g_3(t)=\log(1+t)$ (MaxAE / MAE) |
|---|---:|---:|---:|
| Test 1: Rank invariance $\bar{g \circ x} = \bar{x}$ | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` |
| Test 2: Quantile equivariance $Q_{g \circ x,p}(v) = g(Q_{x,p}(v))$ | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` |
| Test 3: Full operator equivariance $F(g \circ x) = g \circ F(x)$ (non-trivial $T_\theta$) | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` |

Additional unit checks passed:
- Exact self-reconstruction $Q_{x,p}(\bar{x}(p)) = x(p)$: `max_ae = 0.0`.
- Bounds: $\bar{x} \in [0.004444, 1.0]$, $u \in [0.003758, 0.999997]$.
- Differentiability under CUDA AMP: finite, non-zero gradient L1 norms on `rank_op` (`1.505` for `C`, `0.753` for `D`).

---

## 3. What Was Actually Trained

- **Baseline (`A`):** Existing checkpoints `A_seed{42,43,44}.pt` from `stage4_controlled_bundle_audit/checkpoints/` (`20` epochs, `BCEDiceLoss`, `AdamW(lr=2e-3, wd=1e-4)`, `CosineAnnealingLR`, `batch_size=2`, `grad_accum=4`, `amp=true`). Not retrained.
- **Trained Variants (`B`, `C`, `D`):** Trained via `train.py` across seeds `[42, 43, 44]` on `train` (`271` images, `62` subjects) and `val` (`60` images, `13` subjects) using the **exact same** 20-epoch protocol and optimizer as `A`. All 9 runs completed 20 epochs cleanly (`train.py` exit `0`).
  - Best `val` Dice: `B` (`0.8211`, `0.8201`, `0.8191`), `C` (`0.8224`, `0.8172`, `0.8216`), `D` (`0.8301`, `0.8267`, `0.8309`).
- **Checkpoint SHA-256 Hashes:** Recorded for all 12 checkpoints (`A, B, C, D` × `42, 43, 44`) in `results/checkpoint_hashes.csv`.

---

## 4. Quantitative Results

### 4.1 Compute Budget (`results/compute_budget.csv`, `1x1x384x384`, RTX 3050 6GB)

| Arm | Params | FLOPs (`384x384`) | Inference Latency (ms) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|
| `A` | 31,125 | 1,440,055,296 | 3.930 | 32.79 |
| `B` | 31,125 | 1,440,055,296 | 8.043 | 285.82 |
| `C` | 33,654 | 2,166,718,464 | 9.811 | 285.84 |
| `D` | 33,654 | 2,166,718,464 | 45.192 | 512.40 |

### 4.2 Held-Out Test Performance (`79` images, `13` subjects, `3` seeds; `results/test_summary_by_arm.csv`)

Low-contrast nerve sensitivity (`low_contrast_recall`) was defined prior to test evaluation as recall on the bottom tertile ($\le 33.33$rd percentile) of GT nerve pixels ranked by local nerve-vs-background intensity contrast $|x(p) - \bar{x}_{\text{bg}}(W_p)|$ in the $15\times 15$ window on the unmodified image.

| Arm | Dice (seed SD) | clDice (seed SD) | Precision | Recall | Centerline Recall | Excess Comp. | FPR | Low-Contrast Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 0.8336 (0.0008) | 0.9123 (0.0011) | 0.8396 | 0.8307 | 0.9033 | 29.09 | 0.01637 | 0.6127 |
| `B` | 0.8243 (0.0008) | 0.9033 (0.0013) | 0.8408 | 0.8115 | 0.8859 | 27.87 | 0.01583 | 0.5922 |
| `C` | 0.8236 (0.0020) | 0.9027 (0.0010) | 0.8406 | 0.8103 | 0.8860 | 28.69 | 0.01582 | 0.5913 |
| `D` | **0.8341** (0.0013) | **0.9128** (0.0013) | 0.8379 | **0.8332** | **0.9062** | 28.85 | 0.01679 | **0.6171** |

### 4.3 Contrast Robustness (`results/contrast_robustness.csv`, monotonic transforms on `test`)

| Arm | Normal Dice | Low Contrast (`0.35x+0.30`) Dice / Consist. | High Contrast S-Curve Dice / Consist. | Gamma 0.5 Dice / Consist. | Gamma 2.0 Dice / Consist. | Log Nonlinear Dice / Consist. |
|---|---:|---:|---:|---:|---:|---:|
| `A` | 0.8336 | 0.7943 / 0.8952 | 0.8202 / 0.9404 | 0.8264 / 0.9522 | 0.8133 / 0.9233 | 0.8281 / 0.9574 |
| `B` | 0.8243 | **0.8243 / 1.0000** | **0.8243 / 1.0000** | 0.8243 / **1.0000** | **0.8243 / 1.0000** | 0.8243 / **1.0000** |
| `C` | 0.8236 | **0.8236 / 1.0000** | **0.8236 / 1.0000** | 0.8236 / **1.0000** | **0.8236 / 1.0000** | 0.8236 / **1.0000** |
| `D` | **0.8341** | 0.8041 / 0.9073 | 0.8213 / 0.9408 | **0.8285** / 0.9532 | 0.8158 / 0.9285 | **0.8290** / 0.9554 |

### 4.4 Noise Robustness (`results/noise_robustness.csv`, additive Gaussian noise, NOT covered by monotonic equivariance)

| Arm | $\sigma=0.02$ Dice / Consist. / LCR | $\sigma=0.05$ Dice / Consist. / LCR | $\sigma=0.10$ Dice / Consist. / LCR |
|---|---|---|---|
| `A` | 0.8329 / 0.9780 / 0.5999 | **0.8209** / **0.9344** / **0.5344** | 0.7612 / **0.8392** / 0.3701 |
| `B` | 0.8269 / 0.9649 / 0.5922 | 0.8118 / 0.9172 / 0.5095 | 0.7493 / 0.8267 / 0.3376 |
| `C` | 0.8265 / 0.9637 / 0.5909 | 0.8089 / 0.9138 / 0.4967 | 0.7331 / 0.8067 / 0.3032 |
| `D` | **0.8336** / 0.9743 / **0.6045** | 0.8206 / 0.9285 / 0.5323 | **0.7629** / 0.8358 / **0.3746** |

---

## 5. Ablation Findings (`results/test_paired_comparisons.csv`, subject-level bootstrap `n_boot=1000`, `n=13`)

1. **Local CDF vs Baseline (`B - A`):**
   - Dice `-0.00931` `[-0.01189, -0.00647]`, clDice `-0.00909` `[-0.01174, -0.00645]`, Low-Contrast Recall `-0.02047` `[-0.03009, -0.01088]`.
   - **Finding:** Local CDF (`B`) achieves exact `1.0000` monotonic contrast invariance and outperforms `A` under severe low-contrast compression (`0.8243` vs `0.7943`), **but** degrades normal-contrast segmentation quality (`-0.0093` Dice) and noise robustness.
2. **Learned Rank Operator vs Local CDF (`C - B`):**
   - Dice `-0.00075` `[-0.00214, +0.00035]`, clDice `-0.00056` `[-0.00203, +0.00065]`, Low-Contrast Recall `-0.00094` `[-0.00410, +0.00233]`.
   - **Finding:** The learned rank-domain operator $T_\theta$ contributes **no measurable improvement** beyond raw Local CDF (`B`).
3. **Quantile Reconstruction vs Learned Rank Operator (`D - C` and `D - B`):**
   - `D - C`: Dice `+0.01051` `[+0.00824, +0.01319]`, clDice `+0.01009` `[+0.00731, +0.01375]`, Low-Contrast Recall `+0.02587` `[+0.01629, +0.03529]`.
   - **Finding:** Quantile reconstruction restores the `~0.010` Dice lost by Local CDF (`B`/`C`)—**but** because $F(g \circ x) = g \circ F(x)$ is equivariant rather than invariant, feeding $F(x)$ into a standard non-invariant U-Net sacrifices the exact monotonic contrast invariance of `B`/`C`.
4. **Full Proposed Pipeline vs Baseline (`D - A`):**
   - Dice `+0.00045` `[-0.00027, +0.00132]`, clDice `+0.00044` `[-0.00026, +0.00120]`, Low-Contrast Recall `+0.00446` `[-0.00010, +0.00845]`, FPR `+0.00042` `[+0.00007, +0.00076]`.
   - **Finding:** `D` is statistically indistinguishable from `A` on Dice and clDice (and slightly increases FPR), while costing `11.5x` inference latency (`45.19 ms` vs `3.93 ms`) and `15.6x` peak VRAM (`512.4 MB` vs `32.8 MB`).

---

## 6. Failure Cases

- **Subject-level (`results/test_per_subject.csv`):** The hardest subjects (`1_13`, `1_16`, `1_7`) have the lowest Dice across all arms (`A`: `0.7848`, `0.7959`, `0.8131`; `D`: `0.7859`, `0.7974`, `0.8131`), while `B` and `C` drop further (`B`: `0.7697`, `0.7895`, `0.7988`).
- **Low-contrast & flat noisy regions (`B`, `C`):** Because $\bar{x}(p)$ normalizes every $15 \times 15$ window to $[1/225, 1]$, flat background regions with tiny intensity fluctuations are stretched across the full $[0, 1]$ rank range, reducing recall on weak nerves (`-0.0205` low-contrast recall vs `A`) and increasing sensitivity to additive noise (`0.7331` Dice for `C` vs `0.7612` for `A` at $\sigma=0.10$).
- **Equivariance vs invariance mismatch (`D`):** Under `low_contrast` (`0.35x + 0.30`), `D` drops from `0.8341` to `0.8041` (`consistency_dice = 0.9073`) because $F(g \circ x) = g \circ F(x)$ passes the compressed intensity range directly to the non-invariant `StandardUNet`.

---

## 7. Limitations

- **No manual low-contrast nerve annotations:** CCM-Seg does not provide separate low-contrast nerve labels; our `low_contrast_recall` metric is an intensity-contrast stratification of the existing GT masks.
- **Fixed window size & operator capacity:** Only $15 \times 15$ windows and a 3-layer `RankDomainOperator` (`hidden_channels=16`) were tested; multi-scale rank operators were not explored.
- **STE gradient approximation:** `local_quantile` uses a Gaussian-kernel STE in the backward pass, which may limit how aggressively $T_\theta$ departs from identity.

---

## 8. Evidence-Based Conclusion

**NO-GO.** While the local empirical CDF, rank operator, and quantile reconstruction were implemented cleanly and verified to `0.0` MaxAE/MAE across all invariance and equivariance tests:
1. **Local CDF (`B`)** provides exact `1.0000` monotonic contrast invariance but **harms** normal-contrast segmentation (`-0.00931` Dice, `[-0.01189, -0.00647]`) and noise robustness.
2. **Learned rank operator (`C`)** adds **zero** benefit beyond raw Local CDF (`C - B = -0.00075` Dice).
3. **Quantile reconstruction (`D`)** recovers normal-contrast accuracy to match the baseline (`D - A = +0.00045` Dice, `[-0.00027, +0.00132]`), but loses contrast invariance and incurs `11.5x` inference latency and `15.6x` peak VRAM.

The current hypothesis—that learned local rank-domain processing with quantile reconstruction improves low-contrast corneal nerve segmentation over a conventional U-Net—is **not supported** by the evidence.
