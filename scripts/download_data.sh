#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
cd data

echo "Downloading 3 DEV + 4 HELD-OUT public 10x Genomics & OpenProblems UMI datasets (~57 MB total)..."
curl -sL -o cxg_immune_train.h5ad "https://openproblems-data.s3.us-west-2.amazonaws.com/resources_test/task_denoising/cxg_immune_cell_atlas/train.h5ad"
curl -sL -o cxg_immune_test.h5ad  "https://openproblems-data.s3.us-west-2.amazonaws.com/resources_test/task_denoising/cxg_immune_cell_atlas/test.h5ad"
curl -sL -o pbmc_1k_protein_v3.h5 "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_1k_protein_v3/pbmc_1k_protein_v3_filtered_feature_bc_matrix.h5"
curl -sL -o heart_1k_v3.h5        "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/heart_1k_v3/heart_1k_v3_filtered_feature_bc_matrix.h5"
curl -sL -o neuron_1k_v3.h5       "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/neuron_1k_v3/neuron_1k_v3_filtered_feature_bc_matrix.h5"
curl -sL -o pbmc3k_raw.h5ad       "https://falexwolf.de/data/pbmc3k_raw.h5ad"
curl -sL -o malt_10k_v3.h5        "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/malt_10k_protein_v3/malt_10k_protein_v3_filtered_feature_bc_matrix.h5"
curl -sL -o hgmm_1k_v3.h5         "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/hgmm_1k_v3/hgmm_1k_v3_filtered_feature_bc_matrix.h5"
echo "Done."
du -sh .
