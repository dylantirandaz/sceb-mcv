"""
Exact CPU baselines for openproblems-bio/task_denoising:
  - no_denoising
  - magic_sqrt (van Dijk et al. 2018: library-norm -> sqrt -> adaptive Gaussian kNN P^3 -> square -> rescale)
  - magic_log  (log1p variant)
  - knn_smoothing (Wagner et al. 2018 iterative Freeman-Tukey kNN smoothing)
  - mcv_diffusion (openproblems-bio/task_denoising PR #39: global (t, b) MCV-calibrated log1p-CP10k diffusion)
  - perfect_denoising (oracle upper bound)
"""
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


def build_magic_operator(X_norm: np.ndarray, n_pca: int = 100, knn: int = 5, decay: float = 1.0) -> sp.csr_matrix:
    """
    Exact adaptive Gaussian Markov diffusion operator P of MAGIC (van Dijk et al. 2018):
    1. PCA on centered X_norm (up to min(n_pca, n_cells-1, n_genes-1))
    2. k_max = min(3*knn, n_cells-1) nearest neighbors; bandwidth sigma_i = dist to knn-th neighbor
    3. K_{ij} = exp(-(d_{ij} / sigma_i)^decay)
    4. Symmetrize W = (K + K^T) / 2, row-normalize P = D^{-1} W.
    """
    n_cells, n_genes = X_norm.shape
    X_c = X_norm - X_norm.mean(axis=0, keepdims=True)
    n_comp = min(n_pca, n_cells - 1, n_genes - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=0)
    Z = svd.fit_transform(X_c)

    k_max = min(3 * knn + 1, n_cells)
    nn = NearestNeighbors(n_neighbors=k_max, metric="euclidean", n_jobs=-1)
    nn.fit(Z)
    dists, idxs = nn.kneighbors(Z)

    # Adaptive bandwidth = distance to knn-th neighbor (excluding self at col 0)
    sigma = np.maximum(dists[:, min(knn, k_max - 1)], 1e-12)
    aff = np.exp(-((dists / sigma[:, None]) ** decay))

    rows = np.repeat(np.arange(n_cells), k_max)
    cols = idxs.ravel()
    K = sp.csr_matrix((aff.ravel(), (rows, cols)), shape=(n_cells, n_cells))
    W = 0.5 * (K + K.T)
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    row_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    P = sp.diags(1.0 / row_sums) @ W
    return P.tocsr()


def build_knn_sym_operator(X_counts: sp.csr_matrix, n_hvg: int = 2000, n_pca: int = 50, k: int = 15) -> sp.csr_matrix:
    """Symmetrized kNN Markov operator on PCA of log1p-CP10k HVGs (as in PR #39 mcv_diffusion / CellMapper)."""
    n_cells, n_genes = X_counts.shape
    X = X_counts.toarray().astype(np.float64) if sp.issparse(X_counts) else np.asarray(X_counts, dtype=np.float64)
    lib = X.sum(axis=1, keepdims=True)
    Y = np.log1p(X * (1e4 / np.where(lib > 0, lib, 1.0)))

    # Select top n_hvg genes by variance (standard HVG proxy)
    if n_genes > n_hvg:
        var = Y.var(axis=0)
        hvg_idx = np.argpartition(var, -n_hvg)[-n_hvg:]
        Y_hvg = Y[:, hvg_idx]
    else:
        Y_hvg = Y

    Y_c = Y_hvg - Y_hvg.mean(axis=0, keepdims=True)
    n_comp = min(n_pca, n_cells - 1, Y_c.shape[1] - 1)
    Z = TruncatedSVD(n_components=n_comp, random_state=0).fit_transform(Y_c)

    k_use = min(k + 1, n_cells)
    nn = NearestNeighbors(n_neighbors=k_use, metric="euclidean", n_jobs=-1).fit(Z)
    dists, idxs = nn.kneighbors(Z)

    # Exclude self (col 0)
    rows = np.repeat(np.arange(n_cells), k_use - 1)
    cols = idxs[:, 1:].ravel()
    A = sp.csr_matrix((np.ones(rows.size, dtype=np.float64), (rows, cols)), shape=(n_cells, n_cells))
    W = 0.5 * (A + A.T)
    W.data[:] = 1.0  # binary symmetrized kNN
    rs = np.asarray(W.sum(axis=1)).ravel()
    rs = np.where(rs > 0, rs, 1.0)
    return (sp.diags(1.0 / rs) @ W).tocsr()


def run_no_denoising(X_train: sp.csr_matrix) -> np.ndarray:
    return X_train.toarray().astype(np.float64)


def run_magic(X_train: sp.csr_matrix, norm: str = "sqrt", t: int = 3, knn: int = 5, decay: float = 1.0) -> np.ndarray:
    X = X_train.toarray().astype(np.float64)
    lib = X.sum(axis=1, keepdims=True)
    lib_safe = np.where(lib > 0, lib, 1.0)
    X_rel = X / lib_safe
    if norm == "sqrt":
        X_tr = np.sqrt(X_rel)
    elif norm == "log":
        X_tr = np.log1p(X_rel * 1e4)
    else:
        raise ValueError(norm)

    P = build_magic_operator(X_tr, n_pca=100, knn=knn, decay=decay)
    Y = X_tr
    for _ in range(t):
        Y = P @ Y
    if norm == "sqrt":
        X_out = np.square(np.maximum(Y, 0.0)) * lib_safe
    else:
        X_out = np.expm1(np.maximum(Y, 0.0)) * (lib_safe / 1e4)
    return np.maximum(X_out, 0.0)


def run_knn_smoothing(X_train: sp.csr_matrix, k_final: int = 16, d: int = 10) -> np.ndarray:
    """Wagner et al. (2018) iterative Freeman-Tukey kNN smoothing (k = 2, 4, 8, ..., k_final)."""
    X = X_train.toarray().astype(np.float64)
    n_cells, n_genes = X.shape
    S = X.copy()
    k = 1
    while k < min(k_final, n_cells):
        k = min(2 * k, k_final, n_cells)
        lib = S.sum(axis=1, keepdims=True)
        med = float(np.median(lib))
        S_norm = S * (med / np.where(lib > 0, lib, 1.0))
        FT = np.sqrt(S_norm) + np.sqrt(S_norm + 1.0)
        FT_c = FT - FT.mean(axis=0, keepdims=True)
        n_comp = min(d, n_cells - 1, n_genes - 1)
        Z = TruncatedSVD(n_components=n_comp, random_state=0).fit_transform(FT_c)
        nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1).fit(Z)
        _, idxs = nn.kneighbors(Z)
        # Sum raw X over the k nearest neighbors (including self)
        rows = np.repeat(np.arange(n_cells), k)
        cols = idxs.ravel()
        A = sp.csr_matrix((np.ones(rows.size, dtype=np.float64), (rows, cols)), shape=(n_cells, n_cells))
        S = A @ X
    # Rescale rows back to original library size
    lib_orig = X.sum(axis=1, keepdims=True)
    lib_s = S.sum(axis=1, keepdims=True)
    return S * (lib_orig / np.where(lib_s > 0, lib_s, 1.0))


def run_mcv_diffusion(X_train: sp.csr_matrix, seed: int = 0) -> np.ndarray:
    """
    Exact reproduction of openproblems-bio/task_denoising PR #39 (mcv_diffusion):
    Global (t, b) chosen by inner MCV (8/9 : 1/9 binomial split) minimizing log1p-CP10k MSE,
    Z = (1 - b)*Y + b*(P^t Y), output = expm1(Z) rescaled to cell library size.
    """
    from io_and_metrics import split_molecules_mcv, normalize_log_cp10k

    # Inner 8/9 : 1/9 binomial split of X_train
    X_in, X_val = split_molecules_mcv(X_train, train_frac=8.0 / 9.0, seed=seed)
    # Wait: keep all genes & cells aligned with X_train!
    rng = np.random.RandomState(seed)
    c_int = X_train.tocsr().copy()
    c_int.data = np.rint(c_int.data).astype(np.int64)
    c_int.eliminate_zeros()
    in_data = rng.binomial(c_int.data, 8.0 / 9.0)
    val_data = c_int.data - in_data
    X_in = sp.csr_matrix((in_data.astype(np.float64), c_int.indices.copy(), c_int.indptr.copy()), shape=c_int.shape)
    X_val = sp.csr_matrix((val_data.astype(np.float64), c_int.indices.copy(), c_int.indptr.copy()), shape=c_int.shape)
    X_in.eliminate_zeros()
    X_val.eliminate_zeros()

    P_in = build_knn_sym_operator(X_in, n_hvg=2000, n_pca=50, k=15)
    Y_in = normalize_log_cp10k(X_in)
    Y_val = normalize_log_cp10k(X_val)

    t_grid = [1, 2, 4, 8, 16]
    b_grid = [0.2, 0.4, 0.6, 0.8, 1.0]

    best_mse = float("inf")
    best_tb = (1, 0.5)
    cur = Y_in
    t_prev = 0
    for t in t_grid:
        for _ in range(t - t_prev):
            cur = P_in @ cur
        t_prev = t
        for b in b_grid:
            Z = (1.0 - b) * Y_in + b * cur
            mse = float(np.mean((Z - Y_val) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_tb = (t, b)

    t_opt, b_opt = best_tb
    P_full = build_knn_sym_operator(X_train, n_hvg=2000, n_pca=50, k=15)
    Y_full = normalize_log_cp10k(X_train)
    cur = Y_full
    for _ in range(t_opt):
        cur = P_full @ cur
    Z_full = (1.0 - b_opt) * Y_full + b_opt * cur
    X_out = np.expm1(np.maximum(Z_full, 0.0))
    lib_orig = np.asarray(X_train.sum(axis=1)).ravel()[:, None]
    lib_out = X_out.sum(axis=1, keepdims=True)
    return X_out * (lib_orig / np.where(lib_out > 0, lib_out, 1.0))
