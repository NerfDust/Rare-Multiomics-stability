"""Step 1 of the pipeline: load the data once and write everything later steps need.

Writes, under the work folder:

    data/cell_types.csv              cells per type, and which types count as rare
    data/qc_report.csv               how many cells each quality filter removed
    data/protein_gene_links.csv      protein -> gene links found in this dataset
    design/replicates/<rep>.h5ad     one small file per replicate dataset
    design/replicates.csv            what each replicate is
    design/main.csv                  the runs of the main experiment
    design/titration.csv             the runs of the titration experiment (if enabled)
    design/variant_cells/<id>.txt    cells kept in each titration dataset
"""

import os

import anndata as ad
import numpy as np
import pandas as pd

from . import data, design
from .config import paths


def prepare(cfg):
    out = paths(cfg)
    for key in ("data", "design", "replicates", "variant_cells"):
        os.makedirs(out[key], exist_ok=True)

    adata, links = data.load_raw(cfg)
    print(f"Loaded {adata.n_obs:,} cells x {adata.n_vars:,} genes")
    adata.obs_names = adata.obs_names.astype(str)
    adata.var_names = adata.var_names.astype(str)
    adata.var_names_make_unique()

    data.check_raw_counts(adata, cfg["dataset"]["counts_layer"])
    data.add_standard_columns(adata, cfg)
    proteins = data.protein_frame(adata, cfg["dataset"]["protein_obsm_key"])
    if cfg["dataset"]["aggregate_duplicate_proteins"]:
        proteins = data.aggregate_duplicate_proteins(proteins)
    print(f"Protein panel: {proteins.shape[1]} proteins")

    # ----- quality control ---------------------------------------------------
    keep, report = data.quality_mask(adata, proteins, cfg)
    report.to_csv(os.path.join(out["data"], "qc_report.csv"), index=False)
    print(report.to_string(index=False))
    kept_positions = np.flatnonzero(keep)
    obs = adata.obs.iloc[kept_positions][["cell_type", "group", "batch"]]

    # ----- replicate datasets ------------------------------------------------
    rng = np.random.default_rng(cfg["design"]["base_seed"])
    replicates, description = design.assign_replicates(obs, cfg, rng)

    # Abundance is measured over the cells that are actually used.
    used = np.concatenate(list(replicates.values()))
    cell_types = data.cell_type_table(obs["cell_type"].iloc[used], cfg["rarity"]["rare_max_fraction"])
    cell_types.to_csv(out["cell_types"], index=False)
    print(f"\n{used.size:,} cells used, {len(cell_types)} cell types, "
          f"{int(cell_types['rare'].sum())} of them rare "
          f"(under {cfg['rarity']['rare_max_fraction']:.1%} of cells)")

    # ----- protein -> gene links --------------------------------------------
    if links is None and cfg["dataset"]["protein_gene_links"]:
        links_path = cfg["dataset"]["protein_gene_links"]
        if os.path.exists(links_path):
            links = data.read_links_file(links_path)
        else:
            print(f"\nNOTE: protein-gene link file not found: {links_path}")
    if links is not None:
        matched, unlinked = data.match_links(links, proteins.columns, adata.var_names)
        matched.to_csv(out["links"], index=False)
        print(f"Protein-gene links: {matched['protein'].nunique()} of {proteins.shape[1]} proteins linked")
        with open(os.path.join(out["data"], "unlinked_proteins.txt"), "w") as handle:
            handle.write("\n".join(unlinked) + "\n")
    else:
        print("NOTE: no protein-gene links available, so scMODAL cannot run on this dataset.")

    # ----- write one file per replicate dataset -------------------------------
    replicate_labels = {}
    for replicate, positions in replicates.items():
        subset = data.standard_subset(adata, proteins, kept_positions[positions], cfg)
        subset.write_h5ad(os.path.join(out["replicates"], f"{replicate}.h5ad"), compression="gzip")
        replicate_labels[replicate] = subset.obs["cell_type"].astype(str)
    description.to_csv(os.path.join(out["design"], "replicates.csv"), index=False)
    print("\nReplicate datasets:")
    print(description.to_string(index=False))

    # Cells of each type in each replicate: useful for choosing settings.
    counts = pd.DataFrame({rep: labels.value_counts() for rep, labels in replicate_labels.items()})
    counts = counts.reindex(cell_types["cell_type"]).fillna(0).astype(int)
    counts.to_csv(os.path.join(out["data"], "cells_per_type_per_replicate.csv"))

    # ----- design tables -----------------------------------------------------
    main = design.main_design(list(replicates), cfg)
    main.to_csv(os.path.join(out["design"], "main.csv"), index=False)
    print(f"\nMain experiment: {len(main)} runs per method "
          f"({len(replicates)} replicates x {cfg['design']['seeds_per_replicate']} seeds)")

    if cfg["titration"]["enabled"]:
        known = set(cell_types["cell_type"])
        for target in cfg["titration"]["cell_types"]:
            if target not in known:
                raise ValueError(f"titration.cell_types: '{target}' is not a cell type in this dataset")
        titration, keep_cells = design.titration_design(replicate_labels, cfg, rng)
        titration.to_csv(os.path.join(out["design"], "titration.csv"), index=False)
        for dataset_id, names in keep_cells.items():
            with open(os.path.join(out["variant_cells"], f"{dataset_id}.txt"), "w") as handle:
                handle.write("\n".join(names) + "\n")
        print(f"Titration experiment: {len(titration)} runs per method")


def load_design(cfg, design_name):
    """Read a design table written by ``prepare``."""
    path = os.path.join(paths(cfg)["design"], f"{design_name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run the 'prepare' step first"
                                + (" with titration.enabled: true." if design_name == "titration" else "."))
    table = pd.read_csv(path, keep_default_na=False)
    table["dataset_id"] = table["dataset_id"].astype(str)
    return table


def load_design_dataset(cfg, replicate, dataset_id):
    """Load the cells of one dataset of a design, in the standard format."""
    out = paths(cfg)
    adata = ad.read_h5ad(os.path.join(out["replicates"], f"{replicate}.h5ad"))
    variant_file = os.path.join(out["variant_cells"], f"{dataset_id}.txt")
    if dataset_id != replicate:
        with open(variant_file) as handle:
            names = [line.strip() for line in handle if line.strip()]
        adata = adata[names].copy()
    return adata
