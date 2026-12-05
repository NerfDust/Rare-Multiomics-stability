"""Settings for the whole pipeline.

Every setting has a default in ``DEFAULTS`` below. A YAML config file only
needs to list the settings it changes. The loaded config is a plain nested
dictionary, e.g. ``cfg["design"]["seeds_per_replicate"]``.
"""

import copy
import os

import yaml

DEFAULTS = {
    # Everything the pipeline writes goes under this folder.
    "work_dir": "results/run",
    "dataset": {
        # "hao_pbmc"  : Hao et al. 2021 PBMC CITE-seq atlas (downloaded if missing)
        # "h5ad"      : your own .h5ad file (set the keys below to match it)
        # "synthetic" : simulated data, only for testing that the code runs
        "name": "synthetic",
        "path": None,
        "url": "https://exampledata.scverse.org/scvi-tools/pbmc_seurat_v4.h5ad",
        # Column of adata.obs holding the cell type labels used for scoring.
        "cell_type_key": "cell_type",
        # Column that defines replicate datasets when design.mode = by_group.
        "group_key": "donor",
        # Technical batch column inside a replicate. None = treat as one batch.
        "batch_key": None,
        # Where the protein counts live: a key of adata.obsm.
        "protein_obsm_key": "protein_counts",
        # Layer with raw RNA counts. None = adata.X already holds raw counts.
        "counts_layer": None,
        # Keep only cells whose obs column has one of the listed values,
        # e.g. {"time": ["0"]}. Empty = keep everything.
        "subset": {},
        "exclude_cell_types": [],
        # Sum antibody clones named "<protein>-1" and "<protein>-2".
        "aggregate_duplicate_proteins": False,
        # Cell-level quality filters. None = filter not applied.
        "qc": {
            "max_pct_mt": None,
            "min_protein_log_library": None,
            "max_protein_log_library": None,
            "min_proteins_detected": None,
        },
        # CSV with a protein column and a gene column (needed by scMODAL).
        "protein_gene_links": None,
        # Settings used only when name = synthetic.
        "synthetic": {
            "n_cells": 6000,
            "n_genes": 1200,
            "n_noise_proteins": 8,
            "n_donors": 4,
            "seed": 0,
        },
    },
    "design": {
        # by_group      : one replicate dataset per value of dataset.group_key
        # random_splits : disjoint random samples of the pooled dataset
        "mode": "by_group",
        # by_group: use at most this many groups (None = all).
        # random_splits: number of disjoint samples.
        "n_replicates": None,
        # Cap on cells per replicate (None = no cap). Lowers compute cost.
        "cells_per_replicate": None,
        # Keep cell type proportions fixed when sampling cells.
        "stratified": True,
        "seeds_per_replicate": 3,
        "base_seed": 0,
    },
    # Optional second experiment: make an abundant cell type artificially
    # rare and see whether its scores become less stable.
    "titration": {
        "enabled": False,
        "cell_types": [],
        # Number of cells of the target type that are kept.
        "levels": [300, 100, 30, 10],
        "n_replicates": 3,
        "seeds_per_replicate": 3,
    },
    "rarity": {
        # A cell type is "rare" if it makes up less than this share of all cells.
        "rare_max_fraction": 0.01,
        # A cell type is scored in a dataset only if it has at least this many cells there.
        "min_cells": 10,
        # A cell type enters the statistics only if it was scored in at least
        # this many replicate datasets.
        "min_replicates": 3,
    },
    "preprocessing": {
        "n_top_genes": 4000,
        # Drop genes detected in fewer cells than this before feature selection.
        "min_cells_per_gene": 3,
    },
    "neighbors": {
        # Number of nearest neighbours per cell, the common currency of all metrics.
        "k": 20,
    },
    "methods": {
        "wnn": {
            "enabled": True,
            "n_pcs_rna": 30,
            "n_pcs_protein": 18,
            "n_multineighbors": 200,
        },
        "totalvi": {
            "enabled": True,
            "n_latent": 20,
            # None = scvi-tools' own heuristic (400 epochs up to 20,000 cells).
            "max_epochs": None,
            "early_stopping": True,
            "batch_size": 256,
        },
        "scmodal": {
            "enabled": True,
            "repo_dir": "third_party/scMODAL",
            "n_latent": 20,
            "training_steps": 10000,
            "batch_size": 500,
            # How the RNA-side and protein-side embeddings of a cell are merged
            # into one vector: mean | concat | rna | protein
            "combine": "mean",
        },
        # Naive deterministic baseline: principal components of both modalities side by side.
        "pca_concat": {
            "enabled": True,
            "n_pcs_rna": 30,
            "n_pcs_protein": 18,
        },
        # Positive control: pca_concat plus seed-dependent random noise.
        # It must come out as unstable, otherwise the pipeline is broken.
        "noise_control": {
            "enabled": True,
            "n_pcs_rna": 30,
            "n_pcs_protein": 18,
            "noise_sd": 0.5,
        },
    },
    "metrics": {
        # Leiden resolutions tried when looking for the cluster that best matches a cell type.
        "cluster_resolutions": [0.25, 0.5, 1.0, 2.0, 4.0],
        # Number of cells per type used by the size-matched purity score.
        "matched_size": 20,
    },
    "stats": {
        "reference_method": "wnn",
        "compare_methods": ["totalvi", "scmodal"],
        "n_bootstrap": 2000,
        "bootstrap_seed": 0,
        "alpha": 0.05,
    },
    "figures": {
        "methods": ["wnn", "totalvi", "scmodal"],
        "dpi": 300,
        "formats": ["png", "pdf"],
    },
}


def _merge(base, override, path=""):
    """Return ``base`` updated by ``override``, going into nested dictionaries.

    Unknown keys raise an error, so a typo in the config file is caught
    instead of being silently ignored.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        where = f"{path}.{key}" if path else key
        if key not in result:
            known = ", ".join(sorted(result))
            raise KeyError(f"Unknown setting '{where}' in config file. Known settings here: {known}")
        # 'subset' is a free-form dictionary, so it is replaced, not merged.
        if isinstance(result[key], dict) and isinstance(value, dict) and key != "subset":
            result[key] = _merge(result[key], value, where)
        else:
            result[key] = value
    return result


def load_config(path):
    """Read a YAML config file and fill in every setting it does not mention."""
    with open(path) as handle:
        user = yaml.safe_load(handle) or {}
    cfg = _merge(DEFAULTS, user)

    # Relative paths in the config are relative to the config file's folder,
    # so the pipeline behaves the same no matter where it is started from.
    root = os.path.dirname(os.path.abspath(path))
    cfg["root"] = root
    cfg["work_dir"] = _absolute(root, cfg["work_dir"])
    for key in ("path", "protein_gene_links"):
        cfg["dataset"][key] = _absolute(root, cfg["dataset"][key])
    cfg["methods"]["scmodal"]["repo_dir"] = _absolute(root, cfg["methods"]["scmodal"]["repo_dir"])

    _validate(cfg)
    return cfg


def _absolute(root, value):
    if value is None or os.path.isabs(value):
        return value
    return os.path.normpath(os.path.join(root, value))


def _validate(cfg):
    design = cfg["design"]
    if design["mode"] not in ("by_group", "random_splits"):
        raise ValueError("design.mode must be 'by_group' or 'random_splits'")
    if design["mode"] == "random_splits" and not design["n_replicates"]:
        raise ValueError("design.n_replicates is required when design.mode = random_splits")
    if design["seeds_per_replicate"] < 2:
        raise ValueError("design.seeds_per_replicate must be at least 2: one run cannot show run-to-run variation")
    if cfg["dataset"]["name"] not in ("hao_pbmc", "h5ad", "synthetic"):
        raise ValueError("dataset.name must be 'hao_pbmc', 'h5ad' or 'synthetic'")
    if cfg["methods"]["scmodal"]["combine"] not in ("mean", "concat", "rna", "protein"):
        raise ValueError("methods.scmodal.combine must be mean, concat, rna or protein")
    if cfg["neighbors"]["k"] < 2:
        raise ValueError("neighbors.k must be at least 2")


def enabled_methods(cfg):
    """Names of the methods switched on in the config, in a fixed order."""
    return [name for name, settings in cfg["methods"].items() if settings.get("enabled", False)]


def paths(cfg):
    """All folders and files the pipeline writes, in one place."""
    work = cfg["work_dir"]
    return {
        "work": work,
        "data": os.path.join(work, "data"),
        "cell_types": os.path.join(work, "data", "cell_types.csv"),
        "links": os.path.join(work, "data", "protein_gene_links.csv"),
        "design": os.path.join(work, "design"),
        "replicates": os.path.join(work, "design", "replicates"),
        "variant_cells": os.path.join(work, "design", "variant_cells"),
        "runs": os.path.join(work, "runs"),
        "tables": os.path.join(work, "tables"),
        "figures": os.path.join(work, "figures"),
    }
