"""Preprocessing shared by the methods.

Feature selection is done once per dataset and handed to every method, so
that no method gets an advantage (or extra variation) from a different gene
set. Normalisation differs between methods, because each method is run the
way its authors recommend, so only the common building blocks live here.
"""

import warnings

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse


def select_features(adata, cfg):
    """Mark the highly variable genes of this dataset in ``adata.var``.

    Genes seen in almost no cells are removed first. The choice of genes is
    made from this dataset's own counts, as it would be in a real analysis.
    """
    settings = cfg["preprocessing"]
    sc.pp.filter_genes(adata, min_cells=settings["min_cells_per_gene"])
    n_top = min(settings["n_top_genes"], adata.n_vars)
    if n_top >= adata.n_vars:
        adata.var["highly_variable"] = True
        return adata

    several_batches = adata.obs["batch"].nunique() > 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=n_top,
            flavor="seurat_v3",  # works on raw counts
            batch_key="batch" if several_batches else None,
        )
    return adata


def log_normalise(counts, target_sum=1e4):
    """Scale every cell to the same total count, then take log(1 + x)."""
    temporary = ad.AnnData(X=sparse.csr_matrix(counts, dtype=np.float32))
    sc.pp.normalize_total(temporary, target_sum=target_sum)
    sc.pp.log1p(temporary)
    return temporary.X


def clr(protein_counts):
    """Centred log-ratio transform of protein counts, one protein at a time.

    For each protein (column), every value is divided by the geometric mean
    of that protein across cells and then log-transformed. This is the
    normalisation Seurat applies to antibody counts before WNN
    (``NormalizeData(normalization.method = "CLR", margin = 2)``).
    """
    counts = np.asarray(protein_counts, dtype=np.float64)
    log_geometric_mean = np.log1p(counts).mean(axis=0, keepdims=True)
    return np.log1p(counts / np.exp(log_geometric_mean))


def scaled_pca(matrix, n_components, seed):
    """Standardise every feature, then return the top principal components."""
    dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    temporary = ad.AnnData(X=dense.astype(np.float32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.pp.scale(temporary, max_value=10)
        # PCA needs fewer components than there are cells or features.
        n_components = min(n_components, temporary.n_vars - 1, temporary.n_obs - 1)
        sc.pp.pca(temporary, n_comps=n_components, svd_solver="arpack", random_state=seed)
    return np.asarray(temporary.obsm["X_pca"], dtype=np.float64)


def l2_normalise(matrix):
    """Rescale every row to length 1."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
