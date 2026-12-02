import anndata as ad
import scipy.sparse as sp
import sceb_mcv

## VIASH START
par = {
    "input_train": "resources_test/task_denoising/cxg_immune_cell_atlas/train.h5ad",
    "output": "output_sceb_mcv.h5ad",
    "p_inner": 0.8,
    "knn": 5,
    "seed": 0,
}
meta = {
    "name": "sceb_mcv",
}
## VIASH END

print("Load data", flush=True)
input_train = ad.read_h5ad(par["input_train"])
X = input_train.layers["counts"]
X_sp = X if sp.issparse(X) else sp.csr_matrix(X)

print("Run scEB-MCV", flush=True)
denoised = sceb_mcv.denoise_eb_mcv(
    X_sp,
    p_inner=par["p_inner"],
    knn=par["knn"],
    seed=par["seed"],
)

print("Write output AnnData", flush=True)
output = ad.AnnData(
    obs=input_train.obs[[]],
    var=input_train.var[[]],
    uns={
        "dataset_id": input_train.uns["dataset_id"],
        "method_id": meta["name"],
    },
)
output.layers["denoised"] = denoised
output.write_h5ad(par["output"], compression="gzip")
