# Post-Hoc Gate 2b Analysis Report

**Decision: GATE 2b FAILED — STOP. No further tuning; CCM-Seg training was NOT launched.**  
*(Prior Gate 2 results and [results/REPORT.md](REPORT.md) remain unchanged.)*

---

## 1. Reproduction & Input-Leakage Verification
- **One-command reproduction**:
  ```bash
  python -m src.gate2b
  ```
- **Pre-set Gate 2b rule** (written before running Step 4): [results/gate2b_rule.txt](gate2b_rule.txt)
- **Test that `kappa_true` never enters the forward pass of `estimated` models**: `test_kappa_true_never_enters_estimated_forward` in [tests/test_arc_cnn.py](../tests/test_arc_cnn.py) passes `oracle_kappa = NaN` to `CurvatureSteeredCNN(..., kappa_mode="estimated")` and asserts bit-for-bit equality with `oracle_kappa = None` (**PASS**).

---

## 2. Step 1: Oracle Leakage Test (`src/gate2b_step1.py`)
In the original Gate 2 generator (`src/gate2.py`), `oracle` $\kappa$ was **zero (`0.0`) off the ground-truth fibres** and nonzero ($\pm 1/R$) on the fibres (including inside gaps).

### Mask-from-$\kappa$-ALONE Probe (no image, `results/gate2b_step1_probe.csv`)
| Oracle Variant | Probe Dice | Probe clDice | Interpretation |
| :--- | ---: | ---: | :--- |
| `(a)` Current (`0` off-fibre) | **0.4907** | **0.5450** | Leaks GT mask |
| `(b)` Nearest-fibre extended to all pixels/orientations | **0.0000** | **0.0000** | Least leaky (no mask leakage) |
| `(c)` Smooth random background ($\sigma=3$ px, matched std) | 0.0826 | 0.1334 | Minimal leakage |

### Oracle Gains Over `zero` (seeds `0, 1, 2`, `results/gate2b_step1_leakage.csv`)
- `zero` mean `clDice`: `0.9003` (`0.9025, 0.8890, 0.9094`)
- `(a)` `oracle_a_current`: mean `0.9564` (`0.9568, 0.9403, 0.9721`), gain = **`+0.0561`**
- `(b)` `oracle_b_nearest`: mean `0.9403` (`0.9453, 0.9326, 0.9431`), gain = **`+0.0400`** (`71.3%` of gain `(a)`)
- `(c)` `oracle_c_smooth_bg`: mean `0.9349` (`0.9438, 0.9229, 0.9381`), gain = **`+0.0346`** (`61.7%` of gain `(a)`)

**Step 1 check** (`gain_b` and `gain_c >= 0.5 * gain_a = 0.0280`): **PASS**. Variant `(b)` (`oracle_b_nearest`, probe Dice `0.0000`) was selected as the least-leaky oracle for Gate 2b.

---

## 3. Step 2: Estimator Diagnosis (`src/gate2b_step2.py`)
Evaluated on `checkpoints/gate2_estimated_seed42.pt` (trained identically to Gate 2 `estimated` seed 42; no checkpoints had been saved during Gate 2):
- **Learned $\beta$ values** (`softplus(beta_raw)` per layer): `[2.4913, 2.4782, 2.5323]` (barely moved from init `2.127`).
- **Diagnostics on `24` validation images** (`results/gate2b_step2_diag.csv`, matching orientation):

| Region | Pixels | MAE | Pearson $r$ | Sign Agreement | Entropy (max `1.9459`) | Pred Std | True Std |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_fibre` | 7,184 | 0.0468 | **-0.0165** | 0.4745 | 1.5669 | 0.0401 | 0.0399 |
| `gaps` | 1,404 | 0.0307 | 0.5211 | 0.7151 | 1.6212 | 0.0386 | 0.0401 |
| `crossings` | 100 | 0.0512 | **-0.0426** | 0.4400 | 1.5441 | 0.0460 | 0.0361 |

- **Histograms** (`8` uniform bins in `[-0.10, 0.10]`):
  - `all_fibre`: `pred = [110, 865, 1287, 1350, 1375, 1296, 842, 59]` (unimodal around `0`) vs `true = [0, 686, 2759, 0, 0, 3134, 605, 0]` (bimodal).
  - `gaps`: `pred = [15, 160, 231, 286, 305, 256, 148, 3]` vs `true = [0, 167, 567, 0, 0, 572, 98, 0]`.
  - `crossings`: `pred = [5, 16, 18, 18, 9, 17, 17, 0]` vs `true = [0, 9, 20, 0, 0, 70, 1, 0]`.

---

## 4. Step 3: Auxiliary $\kappa$ Supervision Tuning (`src/gate2b.py`)
Added `loss += lambda_k * mean_{fibre pixels, matching ori} |kappa_pred - kappa_true|` (training only; `kappa_true` never enters forward pass) on a separate validation set (`seed=3000` train / `seed=4000` val):
- `lambda_k = 0.1`: `val clDice = 0.9037`, `Dice = 0.8828`
- `lambda_k = 1.0`: `val clDice = 0.9046`, `Dice = 0.8831`
- **Selected**: `lambda_k = 1.0` (`results/gate2b_lambda_tune.csv`).

---

## 5. Step 4: Gate 2b Results (`seeds 10–14`, `results/gate2b_results.csv`)
New synthetic dataset (`seed=5000` train / `seed=6000` val), `oracle = oracle_b_nearest`:

### Summary (Mean and Range across 5 seeds)
| Model | clDice Mean | clDice Range `[min, max]` | Dice Mean | Dice Range `[min, max]` |
| :--- | ---: | :---: | ---: | :---: |
| `zero` | 0.8974 | `[0.8876, 0.9073]` | 0.8626 | `[0.8458, 0.8726]` |
| `learned_const` | 0.8921 | `[0.8891, 0.8976]` | 0.8611 | `[0.8562, 0.8643]` |
| `estimated` | 0.8993 | `[0.8946, 0.9051]` | 0.8679 | `[0.8641, 0.8733]` |
| `estimated_supervised` | **0.8990** | `[0.8933, 0.9052]` | 0.8679 | `[0.8614, 0.8740]` |
| `oracle` (`b_nearest`) | 0.9296 | `[0.8888, 0.9560]` | 0.8965 | `[0.8629, 0.9222]` |

### Per-Seed Paired `clDice` & Differences
| Seed | `zero` | `learned_const` | `estimated` | `estimated_supervised` | `oracle` | `sup - zero` | `sup - const` | `orc - zero` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.8954 | 0.8927 | 0.8946 | 0.8933 | 0.9560 | **-0.0021** | +0.0006 | +0.0606 |
| 11 | 0.8899 | 0.8891 | 0.8992 | 0.9007 | 0.8888 | +0.0108 | +0.0116 | -0.0011 |
| 12 | 0.8876 | 0.8895 | 0.8995 | 0.8992 | 0.8925 | +0.0116 | +0.0098 | +0.0049 |
| 13 | 0.9066 | 0.8976 | 0.8983 | 0.8964 | 0.9554 | **-0.0103** | **-0.0012** | +0.0487 |
| 14 | 0.9073 | 0.8916 | 0.9051 | 0.9052 | 0.9552 | **-0.0021** | +0.0136 | +0.0479 |

- **Paired win check**: `estimated_supervised` beat `zero` in only **2/5** seeds (`11, 12`) and `learned_const` in **4/5** seeds (`10, 11, 12, 14`) -> **`beats_all = False`** (required `5/5` against both).
- **Mean gain ratio**: `sup_gain = 0.8990 - 0.8974 = +0.0016` vs `orc_gain = 0.9296 - 0.8974 = +0.0322` -> **`4.95%`** of oracle gain (required `>= 25%`).
- **Gate 2b Result**: **FAIL (STOP)**.

---

## 6. Deviations
1. **Step 2 checkpoint**: Gate 2 had not saved model weights to disk, so `checkpoints/gate2_estimated_seed42.pt` was trained once with the exact Gate 2 hyperparameters (`seed=42`) before running Step 2 diagnostics.
2. **Oracle `b_nearest` variance**: On seeds `11` and `12` of Gate 2b, `oracle_b_nearest` scored `0.8888` and `0.8925` (similar to `zero`), whereas on seeds `10, 13, 14` it reached `0.955–0.956`.
