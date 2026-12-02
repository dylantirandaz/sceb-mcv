"""
Exact data loaders (10x HDF5 and AnnData h5ad via h5py + scipy.sparse)
and exact openproblems-bio/task_denoising Molecular Cross-Validation split + metrics.
"""
import h5py
import numpy as np
import scipy.sparse as sp


def load_h5ad_counts(path: str, layer: str = "counts") -> sp.csr_matrix:
    """Read a sparse CSR/CSC matrix from an .h5ad file using h5py only."""
    with h5py.File(path, "r") as f:
        if layer is not None and "layers" in f and layer in f["layers"]:
            grp = f["layers"][layer]
        else:
            grp = f["X"]
        if isinstance(grp, h5py.Dataset):
            return sp.csr_matrix(grp[:], dtype=np.float64)
        data = grp["data"][:].astype(np.float64)
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        enc = grp.attrs.get("encoding-type", grp.attrs.get("h5sparse_format", "csr_matrix"))
        if isinstance(enc, bytes):
            enc = enc.decode()
        raw_shape = grp.attrs.get("shape", grp.attrs.get("h5sparse_shape"))
        shape = tuple(int(x) for x in raw_shape)
        if "csc" in enc:
            return sp.csc_matrix((data, indices, indptr), shape=shape).tocsr()
        return sp.csr_matrix((data, indices, indptr), shape=shape)


def load_10x_h5_rna(path: str) -> sp.csr_matrix:
    """Read Gene Expression UMI counts (cells x genes) from a 10x Genomics v3 .h5 file."""
    with h5py.File(path, "r") as f:
        mat = f["matrix"]
        data = mat["data"][:].astype(np.float64)
        indices = mat["indices"][:]
        indptr = mat["indptr"][:]
        shape = tuple(int(x) for x in mat["shape"][:])  # (n_features, n_cells)
        X_csc = sp.csc_matrix((data, indices, indptr), shape=shape)
        # Keep only Gene Expression features (exclude Antibody Capture / ADT)
        ft = mat["features"]["feature_type"][:]
        ft_str = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in ft])
        rna_mask = ft_str == "Gene Expression"
        if not np.all(rna_mask):
            X_csc = X_csc[rna_mask, :]
        # Transpose to (n_cells, n_genes) CSR
        return X_csc.T.tocsr()


def split_molecules_mcv(
    counts: sp.csr_matrix, train_frac: float = 0.9, seed: int = 0
):
    """
    Exact reproduction of openproblems-bio/task_denoising split_molecules:
    Binomial thinning of observed UMI counts into disjoint (X_train, X_test),
    dropping genes with 0 counts in X_train (and cells with 0 counts in either split).
    """
    rng = np.random.RandomState(seed)
    c_int = counts.tocsr().copy()
    c_int.data = np.rint(c_int.data).astype(np.int64)
    c_int.eliminate_zeros()

    train_data = rng.binomial(c_int.data, train_frac)
    test_data = c_int.data - train_data

    X_train = sp.csr_matrix(
        (train_data.astype(np.float64), c_int.indices.copy(), c_int.indptr.copy()),
        shape=c_int.shape,
    )
    X_test = sp.csr_matrix(
        (test_data.astype(np.float64), c_int.indices.copy(), c_int.indptr.copy()),
        shape=c_int.shape,
    )
    X_train.eliminate_zeros()
    X_test.eliminate_zeros()

    # Exact openproblems-bio filter: drop genes with zero train counts,
    # and keep cells with >=1 UMI in both train & test (so normalize_total is well-defined).
    gene_keep = np.asarray(X_train.sum(axis=0)).ravel() > 0
    cell_keep = (np.asarray(X_train.sum(axis=1)).ravel() > 0) & (
        np.asarray(X_test.sum(axis=1)).ravel() > 0
    )
    X_train = X_train[cell_keep][:, gene_keep].tocsr()
    X_test = X_test[cell_keep][:, gene_keep].tocsr()
    return X_train, X_test


def load_dataset_split(name: str, data_dir: str = "/home/dtirandaz/sc-eb-denoise/data", seed: int = 0):
    """Load (X_train, X_test) for a named benchmark dataset."""
    if name == "cxg_immune":
        X_tr = load_h5ad_counts(f"{data_dir}/cxg_immune_train.h5ad", layer="counts")
        X_te = load_h5ad_counts(f"{data_dir}/cxg_immune_test.h5ad", layer="counts")
        return X_tr, X_te
    elif name == "pbmc3k":
        X = load_h5ad_counts(f"{data_dir}/pbmc3k_raw.h5ad", layer=None)
        return split_molecules_mcv(X, train_frac=0.9, seed=seed)
    else:
        path_map = {
            "pbmc_1k_v3": f"{data_dir}/pbmc_1k_protein_v3.h5",
            "heart_1k_v3": f"{data_dir}/heart_1k_v3.h5",
            "neuron_1k_v3": f"{data_dir}/neuron_1k_v3.h5",
            "malt_10k_v3": f"{data_dir}/malt_10k_v3.h5",
            "hgmm_1k_v3": f"{data_dir}/hgmm_1k_v3.h5",
        }
        X = load_10x_h5_rna(path_map[name])
        return split_molecules_mcv(X, train_frac=0.9, seed=seed)


def normalize_log_cp10k(X) -> np.ndarray:
    """Exact scanpy normalize_total(target_sum=1e4) + log1p, returning dense float64."""
    if sp.issparse(X):
        X = X.toarray().astype(np.float64, copy=False)
    else:
        X = np.asarray(X, dtype=np.float64)
    X = np.maximum(X, 0.0)
    rs = X.sum(axis=1, keepdims=True)
    rs_safe = np.where(rs > 0.0, rs, 1.0)
    return np.log1p(X * (1e4 / rs_safe))


def metric_mse_log_cp10k(denoised: np.ndarray, X_test: sp.csr_matrix) -> float:
    """Exact openproblems-bio/task_denoising MSE metric (log1p-CP10k MSE)."""
    Y_pred = normalize_log_cp10k(denoised)
    Y_true = normalize_log_cp10k(X_test)
    diff = Y_pred - Y_true
    return float(np.mean(diff * diff))


def metric_poisson_nll(
    denoised: np.ndarray, X_test: sp.csr_matrix, train_sum: float, cell_scaled: bool = False
) -> float:
    """
    Exact corrected Poisson negative log-likelihood (Batson et al. 2019; openproblems PR #37):
      mean(y_pred - y_true * log(y_pred + 1e-6))
    with y_pred = denoised * sum(test) / sum(train) (global scaling, official protocol),
    or optionally cell-wise library-size scaled (openproblems Issue #38).
    """
    Y_true = X_test.toarray().astype(np.float64) if sp.issparse(X_test) else np.asarray(X_test, dtype=np.float64)
    Y_pred = np.maximum(np.asarray(denoised, dtype=np.float64), 0.0)
    if cell_scaled:
        test_lib = Y_true.sum(axis=1, keepdims=True)
        pred_lib = Y_pred.sum(axis=1, keepdims=True)
        pred_lib = np.where(pred_lib > 0.0, pred_lib, 1.0)
        Y_pred = Y_pred * (test_lib / pred_lib)
    else:
        Y_pred = Y_pred * (Y_true.sum() / float(train_sum))
    return float(np.mean(Y_pred - Y_true * np.log(Y_pred + 1e-6)))


def score_all(denoised: np.ndarray, X_train: sp.csr_matrix, X_test: sp.csr_matrix) -> dict:
    tsum = float(X_train.sum())
    return {
        "mse": metric_mse_log_cp10k(denoised, X_test),
        "poisson": metric_poisson_nll(denoised, X_test, tsum, cell_scaled=False),
        "poisson_cell": metric_poisson_nll(denoised, X_test, tsum, cell_scaled=True),
    }
