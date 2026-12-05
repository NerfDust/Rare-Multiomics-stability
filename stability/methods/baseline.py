"""Two simple reference methods.

pca_concat     A naive integration with no learning step: principal
               components of RNA and of protein, put side by side. It shows
               what a method has to beat.

noise_control  The same embedding plus random noise that depends on the seed.
               This is a positive control. Its instability is known because
               it was put there, so if the statistics do not flag it as
               unstable, the pipeline is not measuring what it should.
"""

import numpy as np

from ..data import counts_matrix
from ..preprocess import clr, log_normalise, scaled_pca


def _standardise(matrix):
    """Give every column mean 0 and standard deviation 1."""
    centred = matrix - matrix.mean(axis=0, keepdims=True)
    spread = centred.std(axis=0, keepdims=True)
    spread[spread == 0] = 1.0
    return centred / spread


def pca_embedding(adata, seed, n_pcs_rna, n_pcs_protein):
    """Principal components of each modality, standardised and concatenated."""
    genes = adata.var["highly_variable"].to_numpy()
    rna = log_normalise(counts_matrix(adata)[:, genes])
    protein = clr(adata.obsm["protein_counts"].to_numpy())
    rna_pcs = scaled_pca(rna, n_pcs_rna, seed)
    protein_pcs = scaled_pca(protein, n_pcs_protein, seed)
    return rna_pcs, protein_pcs


def run_pca_concat(adata, seed, settings, context):
    # The PCA always uses seed 0. ARPACK's starting vector depends on the
    # seed, and in the smoke test that alone moved a few near-tied neighbours,
    # which Leiden then turned into a cluster F1 change of up to 0.08 for a
    # rare type. This baseline must have no randomness at all, so it is fixed.
    rna_pcs, protein_pcs = pca_embedding(adata, 0, settings["n_pcs_rna"], settings["n_pcs_protein"])
    embedding = np.hstack([_standardise(rna_pcs), _standardise(protein_pcs)])
    return {"embedding": embedding, "knn": None, "extra": {}, "info": {}}


def run_noise_control(adata, seed, settings, context):
    # The PCA itself always uses seed 0 here, so the only thing that changes
    # from run to run is the added noise.
    rna_pcs, protein_pcs = pca_embedding(adata, 0, settings["n_pcs_rna"], settings["n_pcs_protein"])
    embedding = np.hstack([_standardise(rna_pcs), _standardise(protein_pcs)])
    rng = np.random.default_rng(seed)
    noisy = embedding + rng.normal(0.0, settings["noise_sd"], size=embedding.shape)
    return {"embedding": noisy, "knn": None, "extra": {}, "info": {"noise_sd": settings["noise_sd"]}}
