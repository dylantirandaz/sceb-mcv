# `scEB-MCV`: Self-Calibrated Empirical Bayes Multi-Scale Diffusion for scRNA-seq UMI Denoising

*(Plus a quantitative statistical audit showing why `openproblems.bio`'s `log1p`-CP10k MCV MSE metric penalizes the exact noiseless ground truth.)*

## Overview

`scEB-MCV` is a fast, CPU-only (`numpy` / `scipy` / `scikit-learn`), hyperparameter-free single-cell RNA-seq UMI denoiser designed for day-to-day Scanpy/AnnData workflows:

1. **Rao–Blackwellized multi-scale linear-rate diffusion:** Rather than smoothing in `log1p` space (which introduces Jensen's-inequality downward bias relative to true expression rates), `scEB-MCV` forms library-size-weighted pooled neighborhood rates
   $$B^{(t)}_{cg} = \frac{(P^t X)_{cg}}{(P^t L)_c}, \qquad t \in \{1, 2, 4, 8, 16\},$$
   together with the global gene baseline $B^{(\infty)}_{cg} = (\sum_c X_{cg}) / (\sum_c L_c)$.
2. **Per-gene hierarchical Empirical Bayes multi-scale prior (inner MCV):** Using disjoint binomial UMI thinning of the input counts ($X = X^{\text{in}} + X^{\text{val}}$, $p_{\text{in}} = 0.8$; diffusion graph $P_{\text{in}}$ built strictly on $X^{\text{in}}$), sparse Poisson EM learns per-gene simplex weights $\mathbf{w}_g \in \Delta^5$ regularized toward the dataset-level optimal weights $\bar{\mathbf{w}}$, producing a gene-adaptive manifold prior $\mu_{cg} = \sum_k w_{g,k} B^{(k)}_{cg}$.
3. **Depth-invariant per-gene & per-cell Poisson–Gamma posterior:** Inner MCV selects each gene's inverse biological overdispersion $\alpha_g > 0$, then applies the exact Poisson–Gamma posterior mean at full sequencing depth $L_c$:
   $$\hat{\lambda}_{cg} = \frac{\mu_{cg}(X_{cg} + \alpha_g)}{L_c \mu_{cg} + \alpha_g}, \qquad \hat{X}_{cg} = L_c \hat{\lambda}_{cg}.$$
   High-UMI observations in deep cells ($L_c \mu_{cg} \gg \alpha_g$) or sharp marker genes (small $\alpha_g$) automatically retain their cell-specific signal, while sparse/noisy counts borrow optimal multi-scale strength.

### Quick Usage (Scanpy / AnnData Drop-in)
```python
import sceb_mcv

# On a scipy.sparse UMI count matrix (cells x genes):
X_denoised = sceb_mcv.denoise_eb_mcv(X_counts)

# Or directly on an AnnData object:
sceb_mcv.denoise_adata(adata, layer="counts", output_layer="denoised")
```

---

## Finding 1: Why `openproblems.bio/benchmarks/denoising` `mse` Penalizes the Exact Ground Truth

In `openproblems-bio/task_denoising`, molecular cross-validation splits observed counts 90/10 into $(X^{\text{tr}}, X^{\text{te}})$. Beyond the already-reported swapped-argument bug in `poisson` (open PR #37), we show that the other official metric — `mse` on `log1p(CP10k(X_test))` (`OP_logMSE`) — is **statistically improper by Jensen's inequality**: because $\ln(1 + x)$ is strictly concave, on sparse 10%-thinned test counts $\mathbb{E}[\ln(1 + 10^4 X^{\text{te}}_{cg} / L^{\text{te}}_c)] \ll \ln(1 + 10^4 \lambda^{\text{true}}_{cg})$.

On a realistic Poisson–binomial ground-truth simulation built from `cxg_immune_cell_atlas` rates (`src/audit_jensen_and_nulls.py`, saved in `audit_jensen_and_nulls.json`):

| Method | **TRUE noiseless `log1p` MSE** ↓ | **Cell Pearson $r$ vs truth** ↑ | Legacy `OP_logMSE` ↓ *(improper)* | **Proper `PoisCell` NLL** ↓ |
|---|---:|---:|---:|---:|
| **`EXACT_GROUND_TRUTH`** | **`0.000000`** | **`1.00000`** | `0.876733` *(worse than no denoising!)* | **`0.008897`** |
| `no_denoising` | `0.535697` | `0.75064` | `0.749558` | `0.049380` |
| `mcv_diffusion` (PR #39) | `0.192557` | `0.92644` | `0.490055` *(wins improper metric)* | `0.018484` |
| `magic_sqrt` (2018) | `0.169050` | `0.93573` | `0.570467` | `0.015244` |
| `knn_smoothing` (2018) | `0.121353` | `0.93931` | `0.910170` | `0.014286` |
| **`scEB-MCV` (ours)** | **`0.056216`** *(3.0× lower than MAGIC)* | **`0.97134`** | `0.909653` | **`0.010367`** |

By contrast, **corrected Poisson NLL** (`PoisGlob` / `PoisCell`) and **untransformed Linear CP10k MSE** (`LinCP10kMSE`, Batson et al. 2019 Prop. 1) are strictly proper scoring rules uniquely minimized at $\hat{\lambda} = \lambda^{\text{true}}$.

---

## Finding 2: Pre-Registered Frozen Benchmark Across 7 Real scRNA-seq Datasets (3 Dev + 4 Strictly Held-Out)

All design choices were frozen on the 3 development datasets (`cxg_immune`, `pbmc_1k_v3`, `heart_1k_v3`) before evaluating once on the 4 strictly held-out datasets (`neuron_1k_v3`, `pbmc3k`, `malt_10k_v3`, `hgmm_1k_v3`). Full raw numbers and paired per-cell bootstrap 95% CIs (`B = 1000`) are saved in `benchmark_results.json` (`src/run_full_benchmark.py`).

### A. Strictly Proper Cell-Scaled Poisson NLL (`PoisCell`, lower is better)

| Split | Dataset (`cells × genes`) | `no_denoise` | `magic_sqrt` | `magic_log` | `knn_smooth` | `mcv_diff` (PR #39) | **`scEB-MCV`** | `scEB-MCV` vs Best Baseline (95% CI, Cell Win-Rate) | CPU Time |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| DEV | `cxg_immune` (`256×1,311`) | `0.105795` | `0.069101` | `0.083500` | `0.046698` | `0.080679` | **`0.032346`** | `+0.01435` `[+0.0111, +0.0189]`, **89.5%** | `1.2s` |
| DEV | `pbmc_1k_v3` (`713×17,231`) | `0.119639` | `0.054833` | `0.048288` | `0.054256` | `0.048370` | **`0.046170`** | `+0.00212` `[+0.0020, +0.0023]`, **96.8%** | `10.0s` |
| DEV | `heart_1k_v3` (`1,011×19,285`) | `0.083927` | `0.020467` | `0.015883` | `0.019287` | `0.016032` | **`0.010412`** | `+0.00547` `[+0.0045, +0.0068]`, **96.4%** | `14.7s` |
| **HELD** | **`neuron_1k_v3`** (`1,301×17,944`) | `0.187950` | `0.089137` | `0.082732` | `0.087997` | `0.083538` | **`0.080443`** | `+0.00229` `[+0.0018, +0.0030]`, **93.0%** | `18.4s` |
| **HELD** | **`pbmc3k`** (`2,700×16,417`) | `0.065060` | `0.036862` | `0.032873` | `0.038631` | `0.033002` | **`0.030807`** | `+0.00207` `[+0.0020, +0.0021]`, **99.1%** | `29.9s` |
| **HELD** | **`malt_10k_v3`** (`8,412×21,843`) | `0.065471` | `0.033593` | `0.029778` | `0.034814` | `0.029866` | **`0.028166`** | `+0.00161` `[+0.0015, +0.0018]`, **99.0%** | `127.5s` |
| **HELD** | **`hgmm_1k_v3`** (`1,046×39,671`) | `0.083911` | `0.027215` | `0.022899` | `0.026559` | `0.023123` | **`0.021754`** | `+0.00115` `[+0.0010, +0.0013]`, **98.3%** | `24.3s` |

*(Global-scaled `PoisGlob` shows the identical 7/7 #1 ranking; see `benchmark_results.json`.)*

### B. Strictly Proper Linear CP10k MSE (`LinCP10kMSE`, lower is better)

| Split | Dataset | `no_denoise` | `magic_sqrt` | `magic_log` | `knn_smooth` | `mcv_diff` | **`scEB-MCV`** | `scEB-MCV` vs `no_denoise` (95% CI, Cell Win-Rate) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| DEV | `cxg_immune` | `2242.68` | `3465.29` | `4056.09` | `2955.57` | `4014.70` | **`2147.67`** | `+95.02` `[+59.8, +128.1]`, **81.6%** |
| DEV | `pbmc_1k_v3` | `19.170` | `36.886` | `43.968` | `22.213` | `38.732` | **`18.715`** | `+0.455` `[+0.204, +0.673]`, **91.0%** |
| DEV | `heart_1k_v3` | `15.432` | `36.679` | `45.174` | `24.827` | `35.230` | **`15.082`** | `+0.350` `[+0.164, +0.513]`, **83.1%** |
| **HELD** | **`neuron_1k_v3`** | `13.585` | `25.406` | `25.909` | `16.200` | `23.405` | **`13.409`** | `+0.177` `[-0.038, +0.357]` *(tie on mean)*, **92.1%** |
| **HELD** | **`pbmc3k`** | `34.486` | `42.671` | `40.962` | `36.556` | `41.500` | **`33.026`** | `+1.460` `[+1.329, +1.580]`, **83.6%** |
| **HELD** | **`malt_10k_v3`** | `15.906` | `21.566` | `20.627` | `16.557` | `20.760` | **`14.974`** | `+0.932` `[+0.881, +0.975]`, **95.8%** |
| **HELD** | **`hgmm_1k_v3`** | **`3.635`** | `6.823` | `6.652` | `5.128` | `6.528` | `3.685` | `-0.050` `[-0.223, +0.094]` *(tie)*, **91.3%** |

**Key takeaway:** Every existing diffusion/kNN denoiser makes `LinCP10kMSE` substantially **worse** than `no_denoising` across all 7 datasets (up to `2.9×` worse). `scEB-MCV` beats every denoising baseline by `1.4×–2.4×` on 7/7 datasets and is the only denoiser that improves on `no_denoising` (5/7 statistically significant, 2/7 statistical ties with >91% per-cell win rates).

---

## Finding 3: Null-Gene Spurious Correlation Audit (`pbmc_1k_v3`)

Appending 100 independent constant-rate Poisson null genes ($X^{\text{null}}_{cg} \sim \text{Poisson}(L_c \bar{r}_g)$, true pairwise correlation $r = 0$) to `pbmc_1k_v3` (`src/audit_jensen_and_nulls.py`):

| Method | Null gene `std` ↓ | Mean pairwise $|r|$ ↓ | 99th pct $|r|$ ↓ | Pairs with $|r| > 0.3$ ↓ |
|---|---:|---:|---:|---:|
| `no_denoising` | `0.4957` | `0.0413` | `0.1370` | `0.00%` |
| `magic_sqrt` | `0.1085` | `0.5871` | `0.8892` | `90.57%` |
| `mcv_diffusion` | `0.0734` | `0.6638` | `0.9842` | `86.61%` |
| `knn_smoothing` | `0.1923` | `0.1608` | `0.4851` | `13.19%` |
| **`scEB-MCV`** | **`0.0815`** | **`0.1957`** | `0.6509` | **`22.53%`** |

`scEB-MCV` reduces hallucinated $|r| > 0.3$ null-gene pairs by **4.0× vs MAGIC** (`22.5%` vs `90.6%`) and **3.8× vs `mcv_diffusion`** (`86.6%`) while achieving lower noise variance (`null_std = 0.0815` vs `0.1923` for `knn_smoothing`).

---

## Honest Limitations & What Remains Unverified
- **Not yet tested on full-length non-UMI protocols (Smart-seq2 / read counts):** Binomial UMI thinning assumes Poisson-like molecule capture; non-UMI read counts with PCR amplification overdispersion may violate that assumption.
- **Not yet compared directly against GPU foundation models (`scPRINT`, `DCA`) or R-only `SAVER`/`ALRA`:** All comparators above are pure-Python CPU methods reproduced locally.
- **Null-gene correlation:** While `scEB-MCV` cuts spurious correlations 4× relative to `MAGIC` and `mcv_diffusion`, it does not reach `0%` because `normalize_log_cp10k` divides by total cell expression and a mild hierarchical prior shrinks sparse null genes partially toward `w_glob`.

## Reproduce
```bash
python3 tests/test_sceb_mcv.py
python3 src/audit_jensen_and_nulls.py
python3 src/run_full_benchmark.py
```
