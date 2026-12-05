"""Simulated CITE-seq-like data.

This exists for one reason: to check that the whole pipeline runs, on a laptop,
in a few minutes, before spending GPU hours on real data. The numbers it
produces say nothing about real biology or about how the methods behave on
real data.

The simulation has the features the pipeline depends on:
  * cell types with very different abundances, several of them under 1%
  * two modalities (RNA counts and surface protein counts) for the same cells
  * some cell types that RNA separates poorly and protein separates well
  * several donors, each with slightly different cell type proportions
  * known protein -> gene links
"""

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

# (name, lineage, share of all cells, strength of the RNA marker signal)
# A low RNA signal means the type is hard to tell apart from its relatives
# using RNA alone, which is where the protein modality helps.
CELL_TYPES = [
    ("CD4 naive", "T", 0.180, 0.6),
    ("CD4 memory", "T", 0.160, 0.6),
    ("CD8 naive", "T", 0.100, 0.6),
    ("CD8 memory", "T", 0.100, 0.6),
    ("Treg", "T", 0.025, 1.0),
    ("T proliferating", "T", 0.004, 1.5),
    ("B naive", "B", 0.080, 1.2),
    ("B memory", "B", 0.050, 1.2),
    ("Plasmablast", "B", 0.004, 1.5),
    ("CD14 Mono", "Myeloid", 0.165, 1.5),
    ("CD16 Mono", "Myeloid", 0.040, 1.2),
    ("cDC", "Myeloid", 0.008, 0.6),
    ("pDC", "Myeloid", 0.005, 1.5),
    ("NK", "NK", 0.070, 1.2),
    ("NK bright", "NK", 0.006, 0.6),
    ("HSPC", "HSPC", 0.003, 1.5),
]

GENES_PER_TYPE = 15
GENES_PER_LINEAGE = 30


def _negative_binomial(rng, mean, theta):
    """Counts with the given mean and extra spread (smaller theta = noisier).

    Drawn as a Poisson whose rate is itself Gamma distributed, which is the
    standard way to write the negative binomial used for count data.
    """
    rate = rng.gamma(shape=theta, scale=mean / theta)
    return rng.poisson(rate)


def make_synthetic(n_cells=6000, n_genes=1200, n_noise_proteins=8, n_donors=4, seed=0):
    """Simulate a dataset. Returns ``(adata, links)``.

    adata.X                       raw RNA counts (cells x genes)
    adata.obsm["protein_counts"]  raw protein counts (cells x proteins)
    adata.obs["cell_type"]        true cell type
    adata.obs["donor"]            donor id
    links                         table with one row per (protein, gene) link
    """
    rng = np.random.default_rng(seed)
    names = [row[0] for row in CELL_TYPES]
    lineages = [row[1] for row in CELL_TYPES]
    shares = np.array([row[2] for row in CELL_TYPES])
    rna_signal = np.array([row[3] for row in CELL_TYPES])
    lineage_names = sorted(set(lineages))
    n_types = len(names)

    n_marker_genes = n_types * GENES_PER_TYPE + len(lineage_names) * GENES_PER_LINEAGE
    if n_genes < n_marker_genes + n_noise_proteins:
        raise ValueError(f"n_genes must be at least {n_marker_genes + n_noise_proteins}")

    # ----- which donor and which cell type each cell belongs to ------------
    donor_of_cell = rng.integers(0, n_donors, size=n_cells)
    type_of_cell = np.empty(n_cells, dtype=int)
    for donor in range(n_donors):
        # Each donor gets its own proportions, close to the overall ones.
        donor_shares = rng.dirichlet(shares * 5000)
        cells = np.flatnonzero(donor_of_cell == donor)
        type_of_cell[cells] = rng.choice(n_types, size=cells.size, p=donor_shares)

    # ----- RNA: log expression of every gene in every cell type -------------
    # Start from a baseline per gene, then raise marker genes.
    log_expression = np.tile(rng.normal(0.0, 1.0, size=n_genes), (n_types, 1))
    type_genes = {}
    lineage_genes = {}
    next_gene = 0
    for t in range(n_types):
        type_genes[t] = np.arange(next_gene, next_gene + GENES_PER_TYPE)
        next_gene += GENES_PER_TYPE
        log_expression[t, type_genes[t]] += rna_signal[t]
    for lineage in lineage_names:
        lineage_genes[lineage] = np.arange(next_gene, next_gene + GENES_PER_LINEAGE)
        next_gene += GENES_PER_LINEAGE
        members = [t for t in range(n_types) if lineages[t] == lineage]
        log_expression[np.ix_(members, lineage_genes[lineage])] += 2.0

    # Turn log expression into proportions that sum to 1 within a cell type.
    proportions = np.exp(log_expression)
    proportions /= proportions.sum(axis=1, keepdims=True)

    library_size = rng.lognormal(mean=np.log(1500), sigma=0.25, size=n_cells)
    rna_mean = library_size[:, None] * proportions[type_of_cell]
    rna_counts = _negative_binomial(rng, rna_mean, theta=5.0)

    # ----- protein: background plus a strong signal on marker proteins ------
    protein_names = []
    linked_genes = []
    signal_types = []  # for each protein, the cell types that carry it
    for t in range(n_types):
        protein_names.append("ADT_" + names[t].replace(" ", "_"))
        linked_genes.append(type_genes[t][0])
        signal_types.append([t])
    for lineage in lineage_names:
        protein_names.append("ADT_lineage_" + lineage)
        linked_genes.append(lineage_genes[lineage][0])
        signal_types.append([t for t in range(n_types) if lineages[t] == lineage])
    noise_genes = rng.choice(np.arange(n_marker_genes, n_genes), size=n_noise_proteins, replace=False)
    for i, gene in enumerate(noise_genes):
        protein_names.append(f"ADT_noise_{i + 1}")
        linked_genes.append(gene)
        signal_types.append([])

    n_proteins = len(protein_names)
    background = rng.lognormal(mean=np.log(8), sigma=0.3, size=n_proteins)
    protein_mean_by_type = np.tile(background, (n_types, 1))
    for p in range(n_proteins):
        protein_mean_by_type[signal_types[p], p] += 150.0

    protein_size = rng.lognormal(mean=0.0, sigma=0.25, size=n_cells)
    protein_mean = protein_size[:, None] * protein_mean_by_type[type_of_cell]
    protein_counts = _negative_binomial(rng, protein_mean, theta=8.0)

    # ----- package everything as an AnnData object --------------------------
    gene_names = [f"G{g + 1:04d}" for g in range(n_genes)]
    cell_names = [f"cell{c + 1:06d}" for c in range(n_cells)]
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical([names[t] for t in type_of_cell], categories=names),
            "lineage": pd.Categorical([lineages[t] for t in type_of_cell]),
            "donor": pd.Categorical([f"D{d + 1}" for d in donor_of_cell]),
        },
        index=cell_names,
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(rna_counts.astype(np.float32)),
        obs=obs,
        var=pd.DataFrame(index=gene_names),
    )
    adata.obsm["protein_counts"] = pd.DataFrame(
        protein_counts.astype(np.float32), index=cell_names, columns=protein_names
    )
    links = pd.DataFrame({"protein": protein_names, "gene": [gene_names[g] for g in linked_genes]})
    return adata, links
