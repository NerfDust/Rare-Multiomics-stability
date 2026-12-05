"""Load a CITE-seq dataset and bring it into one standard format.

Every later step works on AnnData objects that look like this:

    adata.X                       raw RNA counts, sparse, cells x genes
    adata.obsm["protein_counts"]  raw protein counts, a DataFrame, cells x proteins
    adata.obs["cell_type"]        the reference label of each cell
    adata.obs["group"]            replicate group (e.g. donor), if there is one
    adata.obs["batch"]            technical batch, if there is one
"""

import os
import urllib.request

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .synthetic import make_synthetic

# Proteins whose "-1"/"-2" suffix marks different proteins, not antibody clones.
NOT_CLONES = ("Notch", "TCR")

# Spelling differences between the MaxFuse conversion table and the dataset.
PROTEIN_NAME_FIXES = {"CD11a-CD18": "CD11a/CD18", "CD66a-c-e": "CD66a/c/e"}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_raw(cfg):
    """Load the dataset named in the config. Returns ``(adata, links)``.

    ``links`` is a protein -> gene table when the dataset comes with one
    (synthetic data), otherwise None.
    """
    dataset = cfg["dataset"]
    if dataset["name"] == "synthetic":
        return make_synthetic(**dataset["synthetic"])

    path = dataset["path"]
    if path is None:
        raise ValueError("dataset.path must be set for this dataset")
    if not os.path.exists(path):
        if dataset["name"] == "hao_pbmc":
            download(dataset["url"], path)
        else:
            raise FileNotFoundError(f"Dataset file not found: {path}")
    print(f"Reading {path} ...")
    return ad.read_h5ad(path), None


def download(url, path):
    """Download a file, showing progress. Skipped if the file already exists."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading {url}\n        -> {path}")
    partial = path + ".part"

    def report(blocks, block_size, total_size):
        if total_size > 0 and blocks % 2000 == 0:
            done = min(blocks * block_size, total_size)
            print(f"  {done / 1e6:8.0f} / {total_size / 1e6:.0f} MB", flush=True)

    urllib.request.urlretrieve(url, partial, reporthook=report)
    # Rename only when complete, so an interrupted download is never mistaken
    # for a finished file.
    os.replace(partial, path)


# --------------------------------------------------------------------------
# Small helpers for reading parts of an AnnData object
# --------------------------------------------------------------------------
def counts_matrix(adata, layer=None):
    """The raw RNA count matrix as a sparse CSR matrix."""
    matrix = adata.X if layer is None else adata.layers[layer]
    return sparse.csr_matrix(matrix)


def row_sums(matrix):
    """Sum of each row as a flat numpy array (works for sparse and dense)."""
    return np.asarray(matrix.sum(axis=1)).ravel()


def protein_frame(adata, key="protein_counts"):
    """The protein counts as a DataFrame (cells x proteins)."""
    if key not in adata.obsm:
        raise KeyError(f"adata.obsm has no '{key}'. Available: {list(adata.obsm.keys())}")
    proteins = adata.obsm[key]
    if isinstance(proteins, pd.DataFrame):
        frame = proteins.copy()
    else:
        dense = proteins.toarray() if sparse.issparse(proteins) else np.asarray(proteins)
        columns = [f"protein_{i + 1}" for i in range(dense.shape[1])]
        frame = pd.DataFrame(dense, columns=columns)
    frame.index = adata.obs_names
    frame.columns = [str(c) for c in frame.columns]
    return frame.astype(np.float32)


def aggregate_duplicate_proteins(proteins):
    """Add up antibody clones that target the same protein.

    Some panels contain two antibodies against one protein, named
    "<protein>-1" and "<protein>-2". They are summed into one column
    "<protein>". This follows the scvi-tools loader for the Hao et al. dataset.
    """
    result = {}
    summed = set()
    columns = set(proteins.columns)
    for name in proteins.columns:
        pieces = name.split("-")
        root = pieces[0]
        looks_like_clone = len(pieces) > 1 and pieces[-1] in ("1", "2") and root not in NOT_CLONES
        if looks_like_clone and f"{root}-1" in columns and f"{root}-2" in columns:
            if root not in summed:
                result[root] = proteins[f"{root}-1"].to_numpy() + proteins[f"{root}-2"].to_numpy()
                summed.add(root)
        else:
            result[name] = proteins[name].to_numpy()
    return pd.DataFrame(result, index=proteins.index).astype(np.float32)


# --------------------------------------------------------------------------
# Standard columns and quality control
# --------------------------------------------------------------------------
def _require_column(adata, key, what):
    if key not in adata.obs.columns:
        raise KeyError(
            f"{what}: adata.obs has no column '{key}'.\n"
            f"Available columns: {list(adata.obs.columns)}\n"
            f"Set the matching key in the 'dataset' section of the config."
        )


def add_standard_columns(adata, cfg):
    """Copy the configured obs columns to the standard names used everywhere."""
    dataset = cfg["dataset"]
    _require_column(adata, dataset["cell_type_key"], "dataset.cell_type_key")
    adata.obs["cell_type"] = adata.obs[dataset["cell_type_key"]].astype(str).to_numpy()

    if cfg["design"]["mode"] == "by_group":
        _require_column(adata, dataset["group_key"], "dataset.group_key")
        adata.obs["group"] = adata.obs[dataset["group_key"]].astype(str).to_numpy()
    else:
        adata.obs["group"] = "all"

    if dataset["batch_key"]:
        _require_column(adata, dataset["batch_key"], "dataset.batch_key")
        adata.obs["batch"] = adata.obs[dataset["batch_key"]].astype(str).to_numpy()
    else:
        adata.obs["batch"] = "one_batch"


def quality_mask(adata, proteins, cfg):
    """Decide which cells to keep.

    Returns ``(keep, report)``: a True/False array with one entry per cell,
    and a table saying how many cells each filter removed.
    """
    dataset = cfg["dataset"]
    qc = dataset["qc"]
    keep = np.ones(adata.n_obs, dtype=bool)
    report = []

    def apply(name, passes):
        nonlocal keep
        removed = int((keep & ~passes).sum())
        keep = keep & passes
        report.append({"filter": name, "cells_removed": removed, "cells_left": int(keep.sum())})

    labels = adata.obs["cell_type"].to_numpy()
    apply("has a cell type label", ~np.isin(labels, ["nan", "None", "NA", ""]))

    for column, allowed in dataset["subset"].items():
        _require_column(adata, column, "dataset.subset")
        values = adata.obs[column].astype(str).to_numpy()
        passes = np.isin(values, [str(a) for a in allowed])
        if not passes.any():
            raise ValueError(f"dataset.subset: no cell has {column} in {allowed}. "
                             f"Values found: {sorted(set(values))[:20]}")
        apply(f"{column} in {allowed}", passes)

    if dataset["exclude_cell_types"]:
        apply("not an excluded cell type", ~np.isin(labels, dataset["exclude_cell_types"]))

    protein_total = proteins.to_numpy().sum(axis=1)
    with np.errstate(divide="ignore"):
        protein_log_library = np.log(protein_total)
    if qc["min_protein_log_library"] is not None:
        apply("protein log library size above minimum", protein_log_library > qc["min_protein_log_library"])
    if qc["max_protein_log_library"] is not None:
        apply("protein log library size below maximum", protein_log_library < qc["max_protein_log_library"])
    if qc["min_proteins_detected"] is not None:
        detected = (proteins.to_numpy() > 0).sum(axis=1)
        apply("enough proteins detected", detected > qc["min_proteins_detected"])

    if qc["max_pct_mt"] is not None:
        counts = counts_matrix(adata, dataset["counts_layer"])
        mitochondrial = np.asarray(adata.var_names.str.upper().str.startswith("MT-"))
        total = row_sums(counts)
        mt_total = row_sums(counts[:, mitochondrial])
        pct_mt = 100 * mt_total / np.maximum(total, 1)
        apply("mitochondrial percentage below maximum", pct_mt < qc["max_pct_mt"])

    return keep, pd.DataFrame(report)


def check_raw_counts(adata, layer=None, n_check=2000):
    """Stop early if the RNA matrix does not hold raw counts.

    totalVI models raw counts, and normalised values would silently give
    wrong results. Checks a sample of cells for non-negative whole numbers.
    """
    counts = counts_matrix(adata[: min(n_check, adata.n_obs)], layer)
    values = counts.data if sparse.issparse(counts) else np.asarray(counts).ravel()
    if values.size and (values.min() < 0 or not np.allclose(values, np.round(values))):
        where = f"layer '{layer}'" if layer else "adata.X"
        raise ValueError(
            f"{where} does not look like raw counts (found negative or non-integer values). "
            f"Set dataset.counts_layer to the layer that holds raw counts. "
            f"Available layers: {list(adata.layers.keys())}")


def cell_type_table(labels, rare_max_fraction):
    """Count the cells of each type and flag the rare ones."""
    counts = pd.Series(labels).value_counts()
    table = pd.DataFrame({"cell_type": counts.index, "n_cells": counts.to_numpy()})
    table["fraction"] = table["n_cells"] / table["n_cells"].sum()
    table["rare"] = table["fraction"] < rare_max_fraction
    return table


def standard_subset(adata, proteins, positions, cfg):
    """Cut out the given cells and return them in the standard format."""
    subset = adata[positions]
    counts = counts_matrix(subset, cfg["dataset"]["counts_layer"]).astype(np.float32)
    result = ad.AnnData(
        X=counts,
        obs=subset.obs[["cell_type", "group", "batch"]].copy(),
        var=pd.DataFrame(index=adata.var_names.astype(str)),
    )
    for column in ("cell_type", "group", "batch"):
        result.obs[column] = pd.Categorical(result.obs[column].astype(str))
    result.obsm["protein_counts"] = proteins.iloc[positions].copy()
    return result


# --------------------------------------------------------------------------
# Protein -> gene links (used by scMODAL)
# --------------------------------------------------------------------------
def read_links_file(path):
    """Read a protein -> gene table from a CSV file.

    The first column holds protein names, the second gene names. Two
    conventions of the MaxFuse conversion table are understood: a gene entry
    containing "Ignore" is skipped, and several genes for one protein are
    separated by "/".
    """
    table = pd.read_csv(path, encoding="utf-8-sig")
    rows = []
    for protein, genes in zip(table.iloc[:, 0].astype(str), table.iloc[:, 1].astype(str)):
        if "ignore" in genes.lower():
            continue
        protein = protein.strip()
        for gene in genes.split("/"):
            rows.append({"protein": protein, "gene": gene.strip()})
    return pd.DataFrame(rows)


def match_links(links, protein_names, gene_names):
    """Keep the links whose protein and gene both exist in the dataset.

    Returns ``(matched_links, unlinked_proteins)``.
    """
    proteins = set(protein_names)
    genes = set(gene_names)
    rows = []
    for protein, gene in zip(links["protein"], links["gene"]):
        if protein not in proteins and PROTEIN_NAME_FIXES.get(protein) in proteins:
            protein = PROTEIN_NAME_FIXES[protein]
        if protein in proteins and gene in genes:
            rows.append({"protein": protein, "gene": gene})
    matched = pd.DataFrame(rows, columns=["protein", "gene"]).drop_duplicates().reset_index(drop=True)
    unlinked = sorted(proteins - set(matched["protein"]))
    return matched, unlinked
