"""Unit and scientific-property tests for scEB-MCV."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import scipy.sparse as sp
import sceb_mcv


class _MockAnnData:
    def __init__(self, X):
        self.X = X
        self.layers = {"counts": X}

    def copy(self):
        c = _MockAnnData(self.X.copy())
        c.layers = {k: v.copy() for k, v in self.layers.items()}
        return c


def _make_synthetic_scrna(n_cells=180, n_genes=120, n_types=3, seed=7):
    rng = np.random.RandomState(seed)
    labels = rng.randint(0, n_types, size=n_cells)
    # Distinct cell-type expression profiles (positive rates summing to 1)
    base = rng.gamma(shape=0.5, scale=1.0, size=(n_types, n_genes)) + 0.05
    base /= base.sum(axis=1, keepdims=True)
    lam_true = base[labels]
    libs = rng.lognormal(mean=np.log(600.0), sigma=0.4, size=(n_cells, 1))
    counts = rng.poisson(libs * lam_true).astype(np.float64)
    return sp.csr_matrix(counts), lam_true, libs


def test_shapes_nonneg_and_library_conservation():
    X, _, _ = _make_synthetic_scrna()
    out, diag = sceb_mcv.denoise_eb_mcv(X, seed=0, return_diagnostics=True)
    assert out.shape == X.shape
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0)
    lib_in = np.asarray(X.sum(axis=1)).ravel()
    lib_out = out.sum(axis=1)
    rel_err = np.max(np.abs(lib_out - lib_in) / np.maximum(lib_in, 1.0))
    assert rel_err < 1e-4, f"Library size not preserved: max rel_err={rel_err}"
    assert abs(diag["w_glob"].sum() - 1.0) < 1e-6


def test_deterministic_reproducibility():
    X, _, _ = _make_synthetic_scrna()
    out1 = sceb_mcv.denoise_eb_mcv(X, seed=42)
    out2 = sceb_mcv.denoise_eb_mcv(X, seed=42)
    assert np.allclose(out1, out2, atol=1e-6)


def test_beats_raw_on_true_ground_truth():
    X, lam_true, _ = _make_synthetic_scrna(n_cells=240, n_genes=150, n_types=4, seed=11)
    out = sceb_mcv.denoise_eb_mcv(X, seed=0)

    def log_cp10k(M):
        M = M.toarray() if sp.issparse(M) else np.asarray(M, dtype=np.float64)
        rs = M.sum(axis=1, keepdims=True)
        return np.log1p(M * (1e4 / np.where(rs > 0, rs, 1.0)))

    Y_true = np.log1p(1e4 * lam_true)
    mse_raw = float(np.mean((log_cp10k(X) - Y_true) ** 2))
    mse_eb = float(np.mean((log_cp10k(out) - Y_true) ** 2))
    assert mse_eb < 0.35 * mse_raw, f"Expected >65% MSE drop vs raw, got {mse_eb} vs {mse_raw}"


def test_anndata_dropin_wrapper():
    X, _, _ = _make_synthetic_scrna(n_cells=80, n_genes=60, seed=3)
    adata = _MockAnnData(X)
    sceb_mcv.denoise_adata(adata, layer="counts", output_layer="denoised", inplace=True, seed=0)
    assert "denoised" in adata.layers
    assert adata.layers["denoised"].shape == X.shape


if __name__ == "__main__":
    test_shapes_nonneg_and_library_conservation()
    test_deterministic_reproducibility()
    test_beats_raw_on_true_ground_truth()
    test_anndata_dropin_wrapper()
    print("ALL 4 UNIT TESTS PASSED.")
