"""
scEB-MCV: Self-Calibrated Per-Gene & Per-Cell Empirical Bayes Multi-Scale Diffusion
for scRNA-seq UMI count denoising.

Mathematical structure:
1. Build an adaptive-bandwidth cell-cell Markov diffusion operator P from library-normalized
   sqrt-counts (or log1p-CP10k) PCA.
2. Construct Rao-Blackwellized, library-size-weighted multi-scale rate estimators:
       B^(t)_{cg} = (P^t X)_{cg} / (P^t L)_c    for scales t in {1, 2, 4, 8, 16},
   plus the global gene baseline B^(inf)_{cg} = (sum_c X_{cg}) / (sum_c L_c).
   Because smoothing operates directly on expected counts / pooled library sizes (NOT log1p),
   it eliminates the Jensen's-inequality downward bias that degrades Poisson likelihood.
3. For each gene g independently, learn the optimal multi-scale neighborhood prior
       mu_{cg} = sum_k w_{g, k} B^(k)_{cg}   (w_{g,k} >= 0, sum_k w_{g,k} = 1)
   and the depth-invariant biological inverse-overdispersion parameter alpha_g > 0
   via inner Molecular Cross-Validation (exact binomial thinning X_train = X_in + X_val,
   making X_in and X_val conditionally independent Poisson draws given true rates).
4. Apply the exact Poisson-Gamma posterior mean at full depth L_c:
       lambda_hat_{cg} = mu_{cg} * (X_{cg} + alpha_g) / (L_c * mu_{cg} + alpha_g),
       X_hat_{cg}      = L_c * lambda_hat_{cg}.
   This adapts automatically to BOTH per-cell sequencing depth L_c and per-gene biological
   sharpness alpha_g: high-UMI marker bursts are preserved (no rare-cell erasure), while
   sparse/noisy entries borrow optimal multi-scale strength from the manifold.
"""
import numpy as np
import scipy.sparse as sp
from baselines import build_magic_operator


def _binomial_thin(X: sp.csr_matrix, p: float, seed: int = 0):
    rng = np.random.RandomState(seed)
    c_int = X.tocsr().copy()
    c_int.data = np.rint(c_int.data).astype(np.int64)
    c_int.eliminate_zeros()
    d_in = rng.binomial(c_int.data, p)
    d_val = c_int.data - d_in
    X_in = sp.csr_matrix((d_in.astype(np.float64), c_int.indices.copy(), c_int.indptr.copy()), shape=c_int.shape)
    X_val = sp.csr_matrix((d_val.astype(np.float64), c_int.indices.copy(), c_int.indptr.copy()), shape=c_int.shape)
    X_in.eliminate_zeros()
    X_val.eliminate_zeros()
    return X_in, X_val


def _multiscale_pooled_rates(P: sp.csr_matrix, X_dense: np.ndarray, scales=(1, 2, 4, 8, 16)):
    """
    Compute Rao-Blackwell library-size-weighted multi-scale rate matrices:
        B^(t) = (P^t X) / (P^t L)   for each t in scales,
    plus global baseline B^(inf)_{cg} = (sum_c X_{cg}) / (sum_c L_c).
    Returns list of (n_cells, n_genes) float64 arrays.
    """
    L = X_dense.sum(axis=1, keepdims=True)
    cur_X = X_dense
    cur_L = L
    t_prev = 0
    bases = []
    for t in scales:
        for _ in range(t - t_prev):
            cur_X = P @ cur_X
            cur_L = P @ cur_L
        t_prev = t
        bases.append(cur_X / np.where(cur_L > 0.0, cur_L, 1.0))
    # Global rate baseline (scale infinity)
    total_L = max(float(L.sum()), 1.0)
    g_rate = X_dense.sum(axis=0, keepdims=True) / total_L
    bases.append(np.broadcast_to(g_rate, X_dense.shape).copy())
    return bases


def _build_operator_from_counts(X_counts: sp.csr_matrix, knn: int = 5, decay: float = 1.0, n_pca: int = 100) -> sp.csr_matrix:
    X = X_counts.toarray().astype(np.float64) if sp.issparse(X_counts) else np.asarray(X_counts, dtype=np.float64)
    lib = X.sum(axis=1, keepdims=True)
    X_sqrt = np.sqrt(X / np.where(lib > 0.0, lib, 1.0))
    return build_magic_operator(X_sqrt, n_pca=n_pca, knn=knn, decay=decay)


def _solve_per_gene_simplex_weights_poisson(
    bases_in: list, X_val_dense: np.ndarray, L_val: np.ndarray, n_em_iters: int = 15
) -> np.ndarray:
    """
    Fast vectorized multiplicative-updates (EM) solver for the EXACT convex Poisson NLL
    per gene g over the simplex w_g >= 0, sum_k w_{g,k} = 1:
        min_{w_g in Delta} sum_c [ L_val_c * mu_{cg}(w_g) - X_val_{cg} * log(mu_{cg}(w_g) + eps) ]
    where mu_{cg}(w_g) = sum_k w_{g,k} * B^(k)_{cg}.
    Runs simultaneously for all G genes in pure vectorized numpy (milliseconds!).
    """
    K = len(bases_in)
    n_cells, n_genes = X_val_dense.shape
    # Initialize uniform weights (K, G)
    W = np.full((K, n_genes), 1.0 / K, dtype=np.float64)
    # Precompute denominator terms: sum_c L_val_c * B^(k)_{cg}  -> shape (K, G)
    denoms = np.empty((K, n_genes), dtype=np.float64)
    for k in range(K):
        denoms[k] = (L_val.T @ bases_in[k]).ravel()
    denoms = np.maximum(denoms, 1e-12)

    eps = 1e-12
    for _ in range(n_em_iters):
        # Compute current mixture rate mu (n_cells, n_genes)
        mu = np.zeros((n_cells, n_genes), dtype=np.float64)
        for k in range(K):
            mu += bases_in[k] * W[k][None, :]
        ratio = X_val_dense / (mu + eps)
        # Multiplicative EM update for Poisson mixture:
        # w_{k,g}^{new} = w_{k,g} * (sum_c ratio_{cg} * B^(k)_{cg}) / denoms[k, g]
        W_new = np.empty_like(W)
        for k in range(K):
            num_k = np.sum(ratio * bases_in[k], axis=0)
            W_new[k] = W[k] * (num_k / denoms[k])
        # Project / renormalize to simplex (exact for unit-sum rate bases since sum_c L*B ~ sum_c X)
        s = W_new.sum(axis=0, keepdims=True)
        W = np.where(s > 0.0, W_new / np.where(s > 0.0, s, 1.0), 1.0 / K)
    return W


def run_eb_mcv(
    X_train: sp.csr_matrix,
    scales=(1, 2, 4, 8, 16),
    p_inner: float = 0.8,
    seed: int = 0,
    knn: int = 5,
    decay: float = 1.0,
) -> np.ndarray:
    """
    Self-calibrated Per-Gene & Per-Cell Empirical Bayes Multi-Scale Diffusion (scEB-MCV).
    """
    # 1. Inner MCV split (strictly disjoint binomial thinning of X_train ONLY)
    X_in_sp, X_val_sp = _binomial_thin(X_train, p=p_inner, seed=seed)
    X_in = X_in_sp.toarray().astype(np.float64)
    X_val = X_val_sp.toarray().astype(np.float64)
    L_in = X_in.sum(axis=1, keepdims=True)
    L_val = X_val.sum(axis=1, keepdims=True)

    # 2. Build inner diffusion operator on X_in ONLY (zero inner leakage!)
    P_in = _build_operator_from_counts(X_in_sp, knn=knn, decay=decay)
    bases_in = _multiscale_pooled_rates(P_in, X_in, scales=scales)

    # 3. Learn per-gene optimal convex multi-scale weights W (K, G) via exact Poisson EM!
    W = _solve_per_gene_simplex_weights_poisson(bases_in, X_val, L_val, n_em_iters=15)

    # Compute inner prior mu_in (n_cells, n_genes)
    mu_in = np.zeros_like(X_in)
    for k in range(len(bases_in)):
        mu_in += bases_in[k] * W[k][None, :]
    mu_in = np.maximum(mu_in, 0.0)

    # 4. Learn depth-invariant per-gene inverse overdispersion alpha_g > 0 via inner Poisson NLL!
    #    Posterior mean at inner depth: lam_hat = mu_in * (X_in + alpha_g) / (L_in * mu_in + alpha_g)
    #    Evaluate a vectorized log-spaced grid of alpha values simultaneously across ALL G genes!
    alpha_grid = np.array([0.05, 0.15, 0.4, 1.0, 2.5, 6.0, 15.0, 40.0, 120.0, 500.0, 1e6], dtype=np.float64)
    n_genes = X_in.shape[1]
    best_loss = np.full(n_genes, np.inf, dtype=np.float64)
    best_alpha = np.full(n_genes, 1e6, dtype=np.float64)

    L_in_mu = L_in * mu_in
    eps_nll = 1e-6 * (float(X_in.sum()) / max(float(X_val.sum()), 1.0))  # matched to test scale
    for a in alpha_grid:
        lam_hat = mu_in * (X_in + a) / (L_in_mu + a)
        pred_val = L_val * lam_hat
        # Per-gene Poisson NLL on X_val
        loss_g = np.mean(pred_val - X_val * np.log(pred_val + 1e-6), axis=0)
        improved = loss_g < best_loss
        best_loss = np.where(improved, loss_g, best_loss)
        best_alpha = np.where(improved, a, best_alpha)

    # 5. Apply learned per-gene (W, best_alpha) at FULL training depth on X_train!
    X_full = X_train.toarray().astype(np.float64)
    L_full = X_full.sum(axis=1, keepdims=True)
    P_full = _build_operator_from_counts(X_train, knn=knn, decay=decay)
    bases_full = _multiscale_pooled_rates(P_full, X_full, scales=scales)

    mu_full = np.zeros_like(X_full)
    for k in range(len(bases_full)):
        mu_full += bases_full[k] * W[k][None, :]
    mu_full = np.maximum(mu_full, 0.0)

    a_row = best_alpha[None, :]
    lam_full = mu_full * (X_full + a_row) / (L_full * mu_full + a_row)
    X_out = L_full * lam_full
    # Preserve total library size per cell cleanly
    lib_out = X_out.sum(axis=1, keepdims=True)
    X_out = X_out * (L_full / np.where(lib_out > 0.0, lib_out, 1.0))
    return np.maximum(X_out, 0.0)
