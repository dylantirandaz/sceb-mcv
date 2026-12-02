#!/usr/bin/env python3
"""
Frozen pre-registered evaluation across ALL 7 real scRNA-seq UMI datasets:
  - 3 DEV datasets:      cxg_immune, pbmc_1k_v3, heart_1k_v3
  - 4 HELD-OUT datasets: neuron_1k_v3, pbmc3k, malt_10k_v3 (8,412 cells), hgmm_1k_v3 (39,671 genes)

Compares frozen scEB-MCV against:
  no_denoising, magic_sqrt, magic_log, knn_smoothing, mcv_diffusion (PR #39).

Computes exact:
  - PoisGlob    (corrected Poisson NLL, global scaling; openproblems PR #37)
  - PoisCell    (corrected Poisson NLL, cell-wise library scaling; openproblems Issue #38)
  - LinCP10kMSE (strictly proper linear CP10k MSE; Batson et al. 2019 Prop. 1)
  - OP_logMSE   (legacy openproblems log1p-CP10k MSE, reported transparently)
  - Paired cell-level bootstrap 95% CI of scEB-MCV vs. best baseline on PoisCell and LinCP10kMSE.
"""
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

from io_and_metrics import load_dataset_split
from sceb_mcv import denoise_eb_mcv, build_adaptive_diffusion_operator


def _norm_log_cp10k_f32(X):
    if sp.issparse(X):
        X = X.toarray().astype(np.float32)
    else:
        X = np.asarray(X, dtype=np.float32)
    np.maximum(X, 0.0, out=X)
    rs = X.sum(axis=1, keepdims=True, dtype=np.float64)
    scale = (1e4 / np.where(rs > 0.0, rs, 1.0)).astype(np.float32)
    X = X * scale
    np.log1p(X, out=X)
    return X


def run_magic_mem(X_train: sp.csr_matrix, norm: str = "sqrt", t: int = 3, knn: int = 5, decay: float = 1.0) -> np.ndarray:
    """Memory-safe float32 exact MAGIC (scales cleanly to 8,412 x 21,843)."""
    n_cells, n_genes = X_train.shape
    lib = np.asarray(X_train.sum(axis=1)).ravel().astype(np.float64)
    inv_lib = np.where(lib > 0.0, 1.0 / lib, 0.0)
    if norm == "sqrt":
        P = build_adaptive_diffusion_operator(X_train, knn=knn, decay=decay, n_pca=100, seed=0)
    else:
        # Build operator on log1p-CP10k PCA
        X_cp = sp.diags(inv_lib * 1e4) @ X_train
        X_cp.data = np.log1p(X_cp.data)
        if n_cells * n_genes > 30_000_000 and n_genes > 4000:
            m1 = np.asarray(X_cp.mean(axis=0)).ravel()
            m2 = np.asarray(X_cp.power(2).mean(axis=0)).ravel()
            top = np.argpartition(m2 - m1 * m1, -4000)[-4000:]
            Xd = X_cp[:, top].toarray().astype(np.float32)
        else:
            Xd = X_cp.toarray().astype(np.float32)
        Xd -= Xd.mean(axis=0, keepdims=True)
        Z = TruncatedSVD(n_components=min(100, n_cells - 1, Xd.shape[1] - 1), random_state=0).fit_transform(Xd)
        del Xd
        k_max = min(3 * knn + 1, n_cells)
        dists, idxs = NearestNeighbors(n_neighbors=k_max, metric="euclidean", n_jobs=-1).fit(Z).kneighbors(Z)
        sigma = np.maximum(dists[:, min(knn, k_max - 1)], 1e-12)
        aff = np.exp(-((dists / sigma[:, None]) ** decay)).astype(np.float64)
        K = sp.csr_matrix((aff.ravel(), (np.repeat(np.arange(n_cells), k_max), idxs.ravel())), shape=(n_cells, n_cells))
        W = 0.5 * (K + K.T)
        rs = np.asarray(W.sum(axis=1)).ravel()
        P = (sp.diags(np.where(rs > 0.0, 1.0 / rs, 0.0)) @ W).tocsr().astype(np.float32)

    X_csc = X_train.tocsc()
    X_out = np.empty((n_cells, n_genes), dtype=np.float32)
    inv_lib32 = inv_lib[:, None].astype(np.float32)
    lib32 = lib[:, None].astype(np.float32)
    for g0 in range(0, n_genes, 2048):
        g1 = min(g0 + 2048, n_genes)
        X_ch = X_csc[:, g0:g1].toarray().astype(np.float32)
        Y = X_ch * inv_lib32
        if norm == "sqrt":
            np.sqrt(Y, out=Y)
        else:
            Y *= np.float32(1e4)
            np.log1p(Y, out=Y)
        for _ in range(t):
            Y = P @ Y
        np.maximum(Y, 0.0, out=Y)
        if norm == "sqrt":
            np.square(Y, out=Y)
            Y *= lib32
        else:
            np.expm1(Y, out=Y)
            Y *= (lib32 * np.float32(1e-4))
        X_out[:, g0:g1] = Y
    return np.maximum(X_out, 0.0)


def run_knn_smoothing_mem(X_train: sp.csr_matrix, k_final: int = 16, d: int = 10) -> np.ndarray:
    """Memory-safe Wagner et al. 2018 iterative Freeman-Tukey kNN smoothing."""
    n_cells, n_genes = X_train.shape
    S = X_train.tocsr().astype(np.float32)
    k = 1
    while k < min(k_final, n_cells):
        k = min(2 * k, k_final, n_cells)
        lib = np.asarray(S.sum(axis=1)).ravel().astype(np.float64)
        med = float(np.median(lib))
        S_n = sp.diags(np.where(lib > 0, med / lib, 0.0)) @ S
        if n_cells * n_genes > 30_000_000 and n_genes > 4000:
            m1 = np.asarray(S_n.mean(axis=0)).ravel()
            m2 = np.asarray(S_n.power(2).mean(axis=0)).ravel()
            top = np.argpartition(m2 - m1 * m1, -4000)[-4000:]
            Sd = S_n[:, top].toarray().astype(np.float32)
        else:
            Sd = S_n.toarray().astype(np.float32)
        FT = np.sqrt(Sd) + np.sqrt(Sd + 1.0)
        FT -= FT.mean(axis=0, keepdims=True)
        Z = TruncatedSVD(n_components=min(d, n_cells - 1, FT.shape[1] - 1), random_state=0).fit_transform(FT)
        del Sd, FT
        _, idxs = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1).fit(Z).kneighbors(Z)
        A = sp.csr_matrix(
            (np.ones(n_cells * k, dtype=np.float32), (np.repeat(np.arange(n_cells), k), idxs.ravel())),
            shape=(n_cells, n_cells),
        )
        S = A @ X_train.astype(np.float32)
    S_d = S.toarray().astype(np.float32)
    lib_orig = np.asarray(X_train.sum(axis=1)).ravel().astype(np.float64)[:, None]
    lib_s = S_d.sum(axis=1, keepdims=True, dtype=np.float64)
    S_d *= (lib_orig / np.where(lib_s > 0.0, lib_s, 1.0)).astype(np.float32)
    return np.maximum(S_d, 0.0)


def _build_sym_knn_op(X_counts: sp.csr_matrix, n_hvg: int = 2000, n_pca: int = 50, k: int = 15) -> sp.csr_matrix:
    n_cells, n_genes = X_counts.shape
    lib = np.asarray(X_counts.sum(axis=1)).ravel().astype(np.float64)
    X_cp = sp.diags(np.where(lib > 0, 1e4 / lib, 0.0)) @ X_counts
    X_cp.data = np.log1p(X_cp.data)
    if n_genes > n_hvg:
        m1 = np.asarray(X_cp.mean(axis=0)).ravel()
        m2 = np.asarray(X_cp.power(2).mean(axis=0)).ravel()
        top = np.argpartition(m2 - m1 * m1, -n_hvg)[-n_hvg:]
        Yd = X_cp[:, top].toarray().astype(np.float32)
    else:
        Yd = X_cp.toarray().astype(np.float32)
    Yd -= Yd.mean(axis=0, keepdims=True)
    Z = TruncatedSVD(n_components=min(n_pca, n_cells - 1, Yd.shape[1] - 1), random_state=0).fit_transform(Yd)
    del Yd
    k_use = min(k + 1, n_cells)
    _, idxs = NearestNeighbors(n_neighbors=k_use, metric="euclidean", n_jobs=-1).fit(Z).kneighbors(Z)
    rows = np.repeat(np.arange(n_cells), k_use - 1)
    cols = idxs[:, 1:].ravel()
    A = sp.csr_matrix((np.ones(rows.size, dtype=np.float32), (rows, cols)), shape=(n_cells, n_cells))
    W = (A + A.T).tocsr()
    W.data[:] = 1.0
    rs = np.asarray(W.sum(axis=1)).ravel()
    return (sp.diags(np.where(rs > 0, 1.0 / rs, 0.0)) @ W).tocsr().astype(np.float32)


def run_mcv_diffusion_mem(X_train: sp.csr_matrix, seed: int = 0) -> np.ndarray:
    """Memory-safe exact reproduction of openproblems-bio/task_denoising PR #39 (mcv_diffusion)."""
    rng = np.random.RandomState(seed)
    c = X_train.tocsr().copy()
    c.data = np.rint(c.data).astype(np.int64)
    c.eliminate_zeros()
    d_in = rng.binomial(c.data, 8.0 / 9.0)
    d_val = c.data - d_in
    X_in = sp.csr_matrix((d_in.astype(np.float32), c.indices.copy(), c.indptr.copy()), shape=c.shape)
    X_val = sp.csr_matrix((d_val.astype(np.float32), c.indices.copy(), c.indptr.copy()), shape=c.shape)
    X_in.eliminate_zeros(); X_val.eliminate_zeros()

    P_in = _build_sym_knn_op(X_in)
    n_cells, n_genes = X_train.shape
    lib_in = np.asarray(X_in.sum(axis=1)).ravel().astype(np.float64)[:, None]
    lib_val = np.asarray(X_val.sum(axis=1)).ravel().astype(np.float64)[:, None]
    inv_in = (1e4 / np.where(lib_in > 0, lib_in, 1.0)).astype(np.float32)
    inv_val = (1e4 / np.where(lib_val > 0, lib_val, 1.0)).astype(np.float32)

    t_grid = [1, 2, 4, 8, 16]
    b_grid = [0.2, 0.4, 0.6, 0.8, 1.0]
    sse = {(t, b): 0.0 for t in t_grid for b in b_grid}

    X_in_csc = X_in.tocsc()
    X_val_csc = X_val.tocsc()
    for g0 in range(0, n_genes, 2048):
        g1 = min(g0 + 2048, n_genes)
        Yi = np.log1p(X_in_csc[:, g0:g1].toarray().astype(np.float32) * inv_in)
        Yv = np.log1p(X_val_csc[:, g0:g1].toarray().astype(np.float32) * inv_val)
        cur = Yi
        t_prev = 0
        for t in t_grid:
            for _ in range(t - t_prev):
                cur = P_in @ cur
            t_prev = t
            for b in b_grid:
                diff = ((1.0 - b) * Yi + b * cur) - Yv
                sse[(t, b)] += float(np.sum(diff * diff, dtype=np.float64))

    t_opt, b_opt = min(sse, key=sse.get)
    del X_in, X_val, X_in_csc, X_val_csc, P_in

    P_full = _build_sym_knn_op(X_train)
    lib_f = np.asarray(X_train.sum(axis=1)).ravel().astype(np.float64)[:, None]
    inv_f = (1e4 / np.where(lib_f > 0, lib_f, 1.0)).astype(np.float32)
    X_csc = X_train.tocsc()
    X_out = np.empty((n_cells, n_genes), dtype=np.float32)
    for g0 in range(0, n_genes, 2048):
        g1 = min(g0 + 2048, n_genes)
        Yf = np.log1p(X_csc[:, g0:g1].toarray().astype(np.float32) * inv_f)
        cur = Yf
        for _ in range(t_opt):
            cur = P_full @ cur
        Z = (1.0 - b_opt) * Yf + b_opt * cur
        np.maximum(Z, 0.0, out=Z)
        X_out[:, g0:g1] = np.expm1(Z)
    lib_out = X_out.sum(axis=1, keepdims=True, dtype=np.float64)
    X_out *= (lib_f / np.where(lib_out > 0.0, lib_out, 1.0)).astype(np.float32)
    return np.maximum(X_out, 0.0)


def per_cell_metrics(denoised: np.ndarray, X_train: sp.csr_matrix, X_test: sp.csr_matrix):
    """
    Compute exact per-cell losses (1D float64 arrays of length n_cells) in gene chunks
    so even 8,412 x 21,843 uses < 300 MB extra RAM!
    Returns dict of 1D arrays: 'pois_glob', 'pois_cell', 'lin_mse', 'op_log_mse'.
    """
    n_cells, n_genes = X_test.shape
    train_sum = float(X_train.sum())
    test_lib = np.asarray(X_test.sum(axis=1)).ravel().astype(np.float64)
    test_sum = float(test_lib.sum())
    pred_lib = denoised.sum(axis=1, dtype=np.float64)
    pred_lib_safe = np.where(pred_lib > 0.0, pred_lib, 1.0)
    test_lib_safe = np.where(test_lib > 0.0, test_lib, 1.0)

    g_scale = test_sum / train_sum
    c_scale = test_lib / pred_lib_safe

    pois_glob = np.zeros(n_cells, dtype=np.float64)
    pois_cell = np.zeros(n_cells, dtype=np.float64)
    lin_mse = np.zeros(n_cells, dtype=np.float64)
    op_log_mse = np.zeros(n_cells, dtype=np.float64)

    X_te_csc = X_test.tocsc()
    for g0 in range(0, n_genes, 2048):
        g1 = min(g0 + 2048, n_genes)
        Yt = X_te_csc[:, g0:g1].toarray().astype(np.float64)
        Yp = np.maximum(denoised[:, g0:g1].astype(np.float64), 0.0)

        # Global Poisson NLL
        Yp_g = Yp * g_scale
        pois_glob += np.sum(Yp_g - Yt * np.log(Yp_g + 1e-6), axis=1)

        # Cell-scaled Poisson NLL
        Yp_c = Yp * c_scale[:, None]
        pois_cell += np.sum(Yp_c - Yt * np.log(Yp_c + 1e-6), axis=1)

        # Strictly proper Linear CP10k MSE
        Lt = Yt * (1e4 / test_lib_safe[:, None])
        Lp = Yp * (1e4 / pred_lib_safe[:, None])
        d_lin = Lp - Lt
        lin_mse += np.sum(d_lin * d_lin, axis=1)

        # Legacy openproblems log1p-CP10k MSE
        d_log = np.log1p(Lp) - np.log1p(Lt)
        op_log_mse += np.sum(d_log * d_log, axis=1)

    return {
        "pois_glob": pois_glob / n_genes,
        "pois_cell": pois_cell / n_genes,
        "lin_mse": lin_mse / n_genes,
        "op_log_mse": op_log_mse / n_genes,
    }


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, B: int = 1000, seed: int = 42):
    """Bootstrap 95% CI for mean(b - a) (positive = a is lower/better than b)."""
    diff = b - a
    rng = np.random.RandomState(seed)
    n = diff.size
    means = np.empty(B, dtype=np.float64)
    for i in range(B):
        idx = rng.randint(0, n, size=n)
        means[i] = diff[idx].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float(np.mean(diff > 0.0))


def main():
    datasets = [
        ("DEV",  "cxg_immune"),
        ("DEV",  "pbmc_1k_v3"),
        ("DEV",  "heart_1k_v3"),
        ("HELD", "neuron_1k_v3"),
        ("HELD", "pbmc3k"),
        ("HELD", "malt_10k_v3"),
        ("HELD", "hgmm_1k_v3"),
    ]
    all_results = {}
    for split_tag, ds in datasets:
        X_tr, X_te = load_dataset_split(ds, seed=0)
        print(f"\n==================== [{split_tag}] {ds} {X_tr.shape} ====================", flush=True)
        methods = [
            ("no_denoising",  lambda X: X.toarray().astype(np.float32)),
            ("magic_sqrt",    lambda X: run_magic_mem(X, norm="sqrt", t=3)),
            ("magic_log",     lambda X: run_magic_mem(X, norm="log", t=3)),
            ("knn_smoothing", lambda X: run_knn_smoothing_mem(X)),
            ("mcv_diffusion", lambda X: run_mcv_diffusion_mem(X, seed=0)),
            ("scEB-MCV",      lambda X: denoise_eb_mcv(X, seed=0)),
        ]
        ds_res = {}
        cell_vecs = {}
        print(f"  {'Method':15s} | {'PoisGlob':10s} | {'PoisCell':10s} | {'LinCP10kMSE':11s} | {'OP_logMSE':9s} | {'Time':6s}", flush=True)
        print("  " + "-" * 78, flush=True)
        for mname, fn in methods:
            t0 = time.time()
            out = fn(X_tr)
            dt = time.time() - t0
            vecs = per_cell_metrics(out, X_tr, X_te)
            del out
            gc.collect()
            cell_vecs[mname] = vecs
            summary = {k: float(v.mean()) for k, v in vecs.items()}
            summary["time_s"] = round(dt, 2)
            ds_res[mname] = summary
            print(
                f"  {mname:15s} | {summary['pois_glob']:10.6f} | {summary['pois_cell']:10.6f} | "
                f"{summary['lin_mse']:11.4f} | {summary['op_log_mse']:9.5f} | {dt:5.1f}s",
                flush=True,
            )

        # Paired cell-level bootstrap vs best baseline on PoisCell and LinCP10kMSE!
        baselines = ["no_denoising", "magic_sqrt", "magic_log", "knn_smoothing", "mcv_diffusion"]
        best_pc_base = min(baselines, key=lambda m: ds_res[m]["pois_cell"])
        best_lm_base = min(baselines, key=lambda m: ds_res[m]["lin_mse"])
        d_pc, lo_pc, hi_pc, wr_pc = paired_bootstrap_ci(cell_vecs["scEB-MCV"]["pois_cell"], cell_vecs[best_pc_base]["pois_cell"])
        d_lm, lo_lm, hi_lm, wr_lm = paired_bootstrap_ci(cell_vecs["scEB-MCV"]["lin_mse"], cell_vecs[best_lm_base]["lin_mse"])
        ds_res["_vs_best_pois_cell"] = {"best_baseline": best_pc_base, "delta": d_pc, "ci95": [lo_pc, hi_pc], "cell_win_rate": wr_pc}
        ds_res["_vs_best_lin_mse"] = {"best_baseline": best_lm_base, "delta": d_lm, "ci95": [lo_lm, hi_lm], "cell_win_rate": wr_lm}
        print(f"  >> vs best PoisCell ({best_pc_base}): delta = {d_pc:+.6f} (95% CI [{lo_pc:+.6f}, {hi_pc:+.6f}]), cell win-rate = {100*wr_pc:.1f}%", flush=True)
        print(f"  >> vs best LinMSE   ({best_lm_base}): delta = {d_lm:+.4f} (95% CI [{lo_lm:+.4f}, {hi_lm:+.4f}]), cell win-rate = {100*wr_lm:.1f}%", flush=True)
        all_results[ds] = {"split": split_tag, "shape": list(X_tr.shape), "results": ds_res}
        del cell_vecs, X_tr, X_te
        gc.collect()

    out_path = "/home/dtirandaz/sc-eb-denoise/benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved full benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
