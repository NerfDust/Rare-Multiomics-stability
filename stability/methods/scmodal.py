"""scMODAL (Wang et al., Nature Communications 2025).

IMPORTANT, and worth a paragraph in the thesis: scMODAL solves a different
problem from WNN and totalVI. It is built to align two datasets measured on
DIFFERENT cells, using known links between features (here: a protein and the
gene that encodes it). It never uses the fact that, in CITE-seq, RNA and
protein come from the same cell. Training uses adversarial (GAN) learning
plus mutual nearest neighbours on the linked features.

The result is two embeddings per cell in one shared space: one computed from
its RNA and one from its protein. To compare with the other methods, this
wrapper merges them into one vector per cell (their average by default). The
pairing of cells is used only in that last step, never in training. Both
embeddings are saved, so other ways of merging can be tried without retraining.

The input preparation follows the authors' CITE-seq PBMC tutorial:
linked features first, then the remaining features; log-normalise; scale.

scMODAL is not on PyPI. Run setup_scmodal.sh once to fetch it.
"""

import contextlib
import io
import os
import shutil
import sys
import warnings

import anndata as ad
import numpy as np
import scanpy as sc

from ..data import counts_matrix


def _normalised_block(matrix, target_sum=None):
    """Normalise each cell to a common total, then log(1 + x). Returns a dense array."""
    block = ad.AnnData(X=np.asarray(matrix, dtype=np.float32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.pp.normalize_total(block, target_sum=target_sum)
        sc.pp.log1p(block)
    return np.asarray(block.X)


def _scaled(matrix):
    """Standardise every feature and cap extreme values at 10."""
    block = ad.AnnData(X=np.asarray(matrix, dtype=np.float32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.pp.scale(block, max_value=10)
    return block


def build_inputs(adata, links):
    """Arrange the data the way scMODAL expects.

    Returns ``(rna_input, protein_input, n_linked)``. In both inputs the first
    ``n_linked`` columns are the linked features, in matching order: column j
    of the RNA input is the gene that encodes protein column j.
    """
    counts = counts_matrix(adata)
    proteins = adata.obsm["protein_counts"]
    gene_position = {name: i for i, name in enumerate(adata.var_names)}
    protein_position = {name: i for i, name in enumerate(proteins.columns)}

    pairs = [(gene, protein) for protein, gene in zip(links["protein"], links["gene"])
             if gene in gene_position and protein in protein_position]
    if len(pairs) < 5:
        raise RuntimeError(f"Only {len(pairs)} protein-gene links match this dataset; scMODAL needs more.")
    linked_gene_columns = [gene_position[gene] for gene, _ in pairs]
    linked_protein_columns = [protein_position[protein] for _, protein in pairs]

    # Remaining features: highly variable genes and proteins without a link.
    highly_variable = adata.var["highly_variable"].to_numpy()
    linked_genes = set(linked_gene_columns)
    linked_proteins = set(linked_protein_columns)
    other_gene_columns = [i for i in np.flatnonzero(highly_variable) if i not in linked_genes]
    other_protein_columns = [i for i in range(proteins.shape[1]) if i not in linked_proteins]

    protein_values = proteins.to_numpy()
    rna_linked = counts[:, linked_gene_columns].toarray()
    protein_linked = protein_values[:, linked_protein_columns]
    # Linked features of both modalities are brought to the same total per cell.
    target = max(float(np.median(rna_linked.sum(axis=1))), 20.0)
    rna_blocks = [_normalised_block(rna_linked, target)]
    protein_blocks = [_normalised_block(protein_linked, target)]
    if other_gene_columns:
        rna_blocks.append(_normalised_block(counts[:, other_gene_columns].toarray()))
    if other_protein_columns:
        protein_blocks.append(_normalised_block(protein_values[:, other_protein_columns]))

    rna_input = _scaled(np.hstack(rna_blocks))
    protein_input = _scaled(np.hstack(protein_blocks))
    return rna_input, protein_input, len(pairs)


def foscttm(rna_embedding, protein_embedding, max_cells=2000, seed=0):
    """How well the two embeddings of the same cell found each other.

    "Fraction of samples closer than the true match": for a cell's RNA
    embedding, the share of other cells' protein embeddings that are closer
    than its own protein embedding. 0 is perfect, 0.5 is random. Used only as
    a check that training worked; computed on a random subset for speed.
    """
    n_cells = rna_embedding.shape[0]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_cells, size=min(max_cells, n_cells), replace=False)
    a, b = rna_embedding[chosen], protein_embedding[chosen]
    squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    true_match = np.diag(squared)
    closer = (squared < true_match[:, None]).sum(axis=1)
    return float(closer.mean() / (len(chosen) - 1))


def run(adata, seed, settings, context):
    if context.get("links") is None or len(context["links"]) == 0:
        raise RuntimeError("scMODAL needs protein-gene links. Set dataset.protein_gene_links in the "
                           "config (setup_scmodal.sh downloads a table) and run 'prepare' again.")
    repo_dir = settings["repo_dir"]
    if not os.path.isdir(os.path.join(repo_dir, "scmodal")):
        raise RuntimeError(f"scMODAL source not found in {repo_dir}. Run:  bash setup_scmodal.sh")
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    import scmodal
    import torch

    rna_input, protein_input, n_linked = build_inputs(adata, context["links"])
    n_cells = adata.n_obs

    # scMODAL writes a checkpoint during training and reads it back afterwards.
    checkpoint_dir = os.path.join(context["scratch_dir"], f"scmodal_seed{seed}_{os.getpid()}")
    model = scmodal.model.Model(
        batch_size=settings["batch_size"],
        training_steps=settings["training_steps"],
        seed=seed,
        n_latent=settings["n_latent"],
        model_path=checkpoint_dir,
    )
    try:
        # The package prints a lot while training; keep the log readable.
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.preprocess(rna_input, protein_input, shared_gene_num=n_linked)
            model.train()
            model.eval()
    finally:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)

    latent = np.asarray(model.latent, dtype=np.float32)
    device = str(model.device)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not np.isfinite(latent).all():
        raise RuntimeError("scMODAL training diverged (the embedding contains NaN or infinite values).")

    # First n rows: every cell seen through its RNA. Last n rows: through its protein.
    rna_embedding, protein_embedding = latent[:n_cells], latent[n_cells:]
    combine = settings["combine"]
    if combine == "mean":
        embedding = (rna_embedding + protein_embedding) / 2
    elif combine == "concat":
        embedding = np.hstack([rna_embedding, protein_embedding])
    elif combine == "rna":
        embedding = rna_embedding
    else:
        embedding = protein_embedding

    return {
        "embedding": embedding,
        "knn": None,
        "extra": {"embedding_rna": rna_embedding, "embedding_protein": protein_embedding},
        "info": {
            "n_linked_features": n_linked,
            "n_rna_features": int(rna_input.n_vars),
            "n_protein_features": int(protein_input.n_vars),
            "foscttm": foscttm(rna_embedding, protein_embedding),
            "combine": combine,
            "device": device,
        },
    }
