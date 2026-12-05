"""Weighted nearest neighbours (WNN), Hao et al., Cell 2021.

This uses the Python implementation in the `muon` package, not the original
R code in Seurat. The algorithm is the same; small numerical differences from
Seurat are possible. Say "WNN as implemented in muon" in the thesis.

Steps, following the Seurat WNN vignette:
  RNA      log-normalise -> highly variable genes -> scale -> PCA
  protein  CLR normalise -> scale -> PCA
  per-modality nearest neighbours on L2-normalised components
  WNN: for each cell, learn how much to trust each modality, then build one
       neighbour graph from the weighted combination

WNN has no training step. The only randomness is in the approximate
nearest-neighbour search and in the PCA solver, both of which receive the seed.
"""

import warnings

import anndata as ad
import numpy as np

from ..data import counts_matrix
from ..neighbors import knn_from_distance_graph
from ..preprocess import clr, l2_normalise, log_normalise, scaled_pca


def run(adata, seed, settings, context):
    import muon as mu
    import scanpy as sc
    from mudata import MuData

    k = context["k"]
    genes = adata.var["highly_variable"].to_numpy()
    rna_pcs = scaled_pca(log_normalise(counts_matrix(adata)[:, genes]), settings["n_pcs_rna"], seed)
    protein_pcs = scaled_pca(clr(adata.obsm["protein_counts"].to_numpy()), settings["n_pcs_protein"], seed)

    # muon reads each modality's components and neighbours from a MuData object.
    modalities = {}
    for name, components in (("rna", rna_pcs), ("prot", protein_pcs)):
        if components.shape[1] > sc.settings.N_PCS:
            raise ValueError(f"The WNN wrapper supports at most {sc.settings.N_PCS} components per modality")
        # Seurat L2-normalises the components before the neighbour search.
        # They are stored as the data matrix itself (not in .obsm) because that
        # is the one place scanpy and muon both look by default, whatever their version.
        modality = ad.AnnData(X=l2_normalise(components).astype(np.float32))
        modality.obs_names = adata.obs_names
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # transformer="sklearn" = exact search, so this step adds no randomness.
            sc.pp.neighbors(modality, n_neighbors=k, random_state=seed, transformer="sklearn")
        modalities[name] = modality
    mdata = MuData(modalities)

    # Candidate neighbours per modality (200 in Seurat). Cannot exceed the dataset size.
    n_candidates = min(settings["n_multineighbors"], adata.n_obs - 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu.pp.neighbors(mdata, n_neighbors=k, n_multineighbors=n_candidates,
                        key_added="wnn", random_state=seed)

    knn = knn_from_distance_graph(mdata.obsp["wnn_distances"], k)
    rna_weight = mdata.obs["rna:mod_weight"].to_numpy(dtype=np.float32)
    return {
        "embedding": None,
        "knn": knn,
        "extra": {"rna_weight": rna_weight},
        "info": {"mean_rna_weight": float(rna_weight.mean())},
    }
