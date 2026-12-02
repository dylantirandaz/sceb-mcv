# Draft Issue for `openproblems-bio/task_denoising`

**Title:** `mse` metric (`log1p(CP10k(X_test))`) is statistically improper under molecular cross-validation and penalizes the exact noiseless ground truth

### Summary
Alongside the swapped-argument bug in `src/metrics/poisson/script.py` (PR #37), `src/metrics/mse/script.py` computes MSE between `log1p(normalize_total(denoised, 1e4))` and `log1p(normalize_total(X_test, 1e4))`.

Because `log1p` is strictly concave, applying it to 10%-thinned sparse UMI counts `X_test` makes the metric **statistically improper by Jensen's inequality**:
$$\mathbb{E}_{X^{\text{te}} \sim \text{Pois}(L^{\text{te}}\lambda)}\!\left[\ln\!\left(1 + \frac{10^4 X^{\text{te}}}{L^{\text{te}}}\right)\right] \;\ll\; \ln(1 + 10^4 \lambda).$$
As a result, the **exact noiseless ground-truth expression matrix $\lambda^{\text{true}}$ itself** receives a worse `mse` score than doing nothing (`no_denoising`), while methods that smooth in `log1p` space gain an artificial advantage precisely because their Jensen downward bias matches the downward-biased test target.

### Minimal Reproducible Demonstration
Using realistic rates derived from `resources_test/task_denoising/cxg_immune_cell_atlas` (`src/audit_jensen_and_nulls.py` in https://github.com/dylantirandaz/sceb-mcv), simulating Poisson UMI counts and applying the exact 90/10 `split_molecules` protocol:

| Method | TRUE noiseless `log1p` MSE ↓ | Official `OP_logMSE` ↓ | Corrected `PoisCell` NLL ↓ |
|---|---:|---:|---:|
| **`EXACT_GROUND_TRUTH`** | **`0.000000`** | **`0.876733`** *(worse than `no_denoising`!)* | **`0.008897`** |
| `no_denoising` | `0.535697` | `0.749558` | `0.049380` |
| `magic_sqrt` | `0.169050` | `0.570467` | `0.015244` |
| `mcv_diffusion` (PR #39) | `0.192557` | `0.490055` | `0.018484` |
| `scEB-MCV` | **`0.056216`** | `0.909653` | **`0.010367`** |

### Suggested Fix (Consistent with Batson et al. 2019 Proposition 1)
1. Merge PR #37 to fix the argument order in `poisson` (and consider adding cell-wise library-scaled Poisson NLL per Issue #38).
2. Replace or supplement `log1p`-transformed `mse` with **untransformed linear CP10k MSE** (which is strictly proper under binomial molecule thinning: $\mathbb{E}[X^{\text{te}}/L^{\text{te}} \mid \lambda] = \lambda$, so $\lambda^{\text{true}}$ is the unique minimizer).
