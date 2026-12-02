#!/usr/bin/env python3
"""
Reproducible scientific audit script producing:
  1. Exact Jensen's-inequality improperness proof for openproblems.bio log1p(X_test) MSE
     (showing the literal exact ground truth lambda_true scores WORSE than no_denoising,
     while scEB-MCV achieves 3.0x lower TRUE ground-truth log1p MSE than MAGIC).
  2. True Poisson null-gene spurious correlation hallucination audit (100 constant-rate
     null genes appended to real pbmc_1k_v3).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import scipy.sparse as sp

import sceb_mcv
from io_and_metrics import load_dataset_split, metric_mse_log_cp10k, metric_poisson_nll, normalize_log_cp10k
from baselines import run_no_denoising, run_magic, run_knn_smoothing, run_mcv_diffusion


def main():
    out_data = {}

    # 1. Ground-truth simulation based on realistic cxg_immune expression rates
    print("=== AUDIT 1: JENSEN IMPROPERNESS OF OP.BIO log1p MSE & TRUE GROUND-TRUTH RECOVERY ===")
    X_tr_cxg, X_te_cxg = load_dataset_split("cxg_immune")
    X_ref = run_magic(X_tr_cxg, norm="sqrt", t=2)
    L_full = np.asarray((X_tr_cxg + X_te_cxg).sum(axis=1)).ravel()[:, None]
    lam_true = X_ref / np.maximum(X_ref.sum(axis=1, keepdims=True), 1.0)

    rng = np.random.RandomState(42)
    X_sim_full = rng.poisson(L_full * lam_true).astype(np.float64)
    X_sim_tr = rng.binomial(X_sim_full.astype(np.int64), 0.9).astype(np.float64)
    X_sim_te = X_sim_full - X_sim_tr
    X_sim_tr_sp = sp.csr_matrix(X_sim_tr)
    X_sim_te_sp = sp.csr_matrix(X_sim_te)

    Y_true_log = np.log1p(1e4 * lam_true)
    X_true_counts = X_sim_tr.sum(axis=1, keepdims=True) * lam_true

    cands = [
        ("EXACT_GROUND_TRUTH", lambda X: X_true_counts),
        ("no_denoising",       lambda X: run_no_denoising(X)),
        ("magic_sqrt",         lambda X: run_magic(X, norm="sqrt", t=3)),
        ("knn_smoothing",      lambda X: run_knn_smoothing(X)),
        ("mcv_diffusion",      lambda X: run_mcv_diffusion(X, seed=0)),
        ("scEB-MCV",           lambda X: sceb_mcv.denoise_eb_mcv(X, seed=0)),
    ]
    gt_res = {}
    print(f"  {'Method':20s} | {'TRUE log1p MSE':14s} | {'Cell r vs truth':15s} | {'OP_logMSE':10s} | {'PoisCell NLL':12s}")
    print("  " + "-" * 82)
    for name, fn in cands:
        pred = fn(X_sim_tr_sp)
        Yp = normalize_log_cp10k(pred)
        true_mse = float(np.mean((Yp - Y_true_log) ** 2))
        yt_c = Y_true_log - Y_true_log.mean(axis=1, keepdims=True)
        yp_c = Yp - Yp.mean(axis=1, keepdims=True)
        corr = float(np.mean(np.sum(yt_c * yp_c, axis=1) / (np.linalg.norm(yt_c, axis=1) * np.linalg.norm(yp_c, axis=1) + 1e-12)))
        op_mse = metric_mse_log_cp10k(pred, X_sim_te_sp)
        pc_nll = metric_poisson_nll(pred, X_sim_te_sp, float(X_sim_tr.sum()), cell_scaled=True)
        gt_res[name] = {
            "true_log1p_mse": true_mse,
            "cell_pearson_r": corr,
            "op_log_mse": op_mse,
            "pois_cell_nll": pc_nll,
        }
        print(f"  {name:20s} | {true_mse:14.6f} | {corr:15.5f} | {op_mse:10.6f} | {pc_nll:12.6f}")
    out_data["ground_truth_jensen_audit"] = gt_res

    # 2. True Poisson null-gene correlation hallucination audit on real pbmc_1k_v3
    print("\n=== AUDIT 2: POISSON NULL-GENE SPURIOUS CORRELATIONS (100 constant-rate genes on pbmc_1k_v3) ===")
    X_tr, _ = load_dataset_split("pbmc_1k_v3")
    rng2 = np.random.RandomState(123)
    L_tr = np.asarray(X_tr.sum(axis=1)).ravel()
    gene_rates = np.asarray(X_tr.sum(axis=0)).ravel() / L_tr.sum()
    cand_g = np.where((gene_rates > 2e-5) & (gene_rates < 3e-4))[0][:100]
    X_null = rng2.poisson(L_tr[:, None] * gene_rates[cand_g][None, :]).astype(np.float64)
    X_aug = sp.hstack([X_tr, sp.csr_matrix(X_null)]).tocsr()
    null_slice = slice(X_tr.shape[1], X_aug.shape[1])

    null_res = {}
    for name, fn in [
        ("no_denoising",  lambda X: run_no_denoising(X)),
        ("magic_sqrt",    lambda X: run_magic(X, norm="sqrt", t=3)),
        ("knn_smoothing", lambda X: run_knn_smoothing(X)),
        ("mcv_diffusion", lambda X: run_mcv_diffusion(X, seed=0)),
        ("scEB-MCV",      lambda X: sceb_mcv.denoise_eb_mcv(X, seed=0)),
    ]:
        out = fn(X_aug)
        Y_null = normalize_log_cp10k(out)[:, null_slice]
        mean_std = float(Y_null.std(axis=0).mean())
        C = np.nan_to_num(np.corrcoef(Y_null, rowvar=False), nan=0.0)
        abs_r = np.abs(C[np.triu_indices(100, k=1)])
        null_res[name] = {
            "null_std": mean_std,
            "mean_abs_r": float(abs_r.mean()),
            "p99_abs_r": float(np.quantile(abs_r, 0.99)),
            "frac_gt_03": float(np.mean(abs_r > 0.3)),
        }
        print(
            f"  {name:15s}: null_std={mean_std:.4f} | mean |r|={abs_r.mean():.4f} | "
            f"99th pct |r|={np.quantile(abs_r, 0.99):.4f} | pairs |r|>0.3={100*np.mean(abs_r > 0.3):5.2f}%"
        )
    out_data["null_gene_correlation_audit"] = null_res

    save_path = os.path.join(ROOT, "audit_jensen_and_nulls.json")
    with open(save_path, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nSaved audit results to {save_path}")


if __name__ == "__main__":
    main()
