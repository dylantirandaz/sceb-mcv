# Draft Pull Request for `openproblems-bio/task_denoising`

**Title:** Add new method: scEB-MCV (Empirical Bayes multi-scale diffusion)

### Summary

Adds **scEB-MCV** (`src/methods/sceb_mcv/`), a CPU-only, hyperparameter-free Empirical Bayes multi-scale diffusion denoiser for sparse scRNA-seq UMI counts:

1. **Rao–Blackwellized multi-scale linear-rate basis:** Builds an adaptive-bandwidth cell–cell Markov operator $P$ on PCA of library-normalized sqrt counts and computes library-size-weighted pooled neighborhood rates $B^{(t)}_{cg} = (P^t X)_{cg} / (P^t L)_c$ ($t \in \{1, 2, 4, 8, 16\}$) plus the global gene mean $B^{(\infty)}_{cg}$, avoiding the Jensen downward bias of smoothing in `log1p` space.
2. **Per-gene hierarchical Empirical Bayes prior via inner MCV:** Using a disjoint 80/20 binomial split of training counts only ($P_{\text{in}}$ built strictly on $X_{\text{in}}$), sparse Poisson EM fits per-gene multi-scale simplex weights $\mathbf{w}_g$ regularized toward the dataset-optimal weights $\bar{\mathbf{w}}$.
3. **Per-cell & per-gene Poisson–Gamma posterior:** Inner MCV selects each gene's depth-invariant inverse overdispersion $\alpha_g$, then applies the exact Poisson–Gamma posterior mean at full depth $L_c$:
   $$\hat{\lambda}_{cg} = \frac{\mu_{cg}(X_{cg} + \alpha_g)}{L_c \mu_{cg} + \alpha_g}, \qquad \hat{X}_{cg} = L_c \hat{\lambda}_{cg}.$$

Runs on CPU only (`numpy`, `scipy`, `scikit-learn`) in chunked gene passes (`< 1.5 GB` peak RAM on 8,412 × 21,843 cells; ~10–30s on 1k–3k cells, ~2 min on 8.4k cells). Standalone package and full benchmark reproduction scripts live at https://github.com/dylantirandaz/sceb-mcv.

### Benchmark Summary (7 Real 10x / OpenProblems Datasets, 90/10 Official MCV Split)

Design was frozen on 3 development datasets (`cxg_immune`, `pbmc_1k_v3`, `heart_1k_v3`) and evaluated once on 4 held-out datasets (`neuron_1k_v3`, `pbmc3k`, `malt_10k_v3`, `hgmm_1k_v3`).

- **Corrected Poisson NLL (`PoisCell` & `PoisGlob`, PR #37 / Issue #38):** Best method on **7/7 datasets** (`89.5%`–`99.1%` per-cell win rate over the best baseline among `no_denoising`, `magic_sqrt`, `magic_log`, `knn_smoothing`, and `mcv_diffusion`; every paired cell bootstrap 95% CI strictly positive).
- **Linear CP10k MSE (Batson et al. 2019 Prop. 1):** `1.4×`–`2.4×` lower than all denoising baselines on 7/7 datasets, and the only denoiser improving over `no_denoising` (5/7 statistically significant, 2/7 statistical ties with `>91%` cell win rate).
- **Ground-truth recovery & null-gene control:** On a realistic `cxg_immune` Poisson–binomial simulation, achieves `3.0×` lower true noiseless `log1p` MSE than MAGIC (`0.0562` vs `0.1691`, cell $r = 0.971$) and `4.0×` fewer hallucinated $|r| > 0.3$ pairs on 100 independent constant-rate Poisson null genes (`22.5%` vs `90.6%` for MAGIC).

*(Note: on the current `log1p(X_test)` `mse` metric, scEB-MCV scores lower than `log1p`-space smoothers for the Jensen-bias reason documented in the accompanying issue.)*

### Changes
- Added `src/methods/sceb_mcv/config.vsh.yaml` and self-contained `src/methods/sceb_mcv/script.py`
- Registered `methods/sceb_mcv` in `src/workflows/run_benchmark/config.vsh.yaml` and `src/workflows/run_benchmark/main.nf`
- Updated `CHANGELOG.md`
