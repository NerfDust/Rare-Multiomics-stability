"""The experimental design: which datasets, and which seeds on each dataset.

Two sources of run-to-run variation are separated on purpose:

  * the SEED: the same method on the same cells, started from a different
    random seed. This is the method's own randomness.
  * the REPLICATE DATASET: a different set of cells (another donor, or another
    random sample of the atlas). This is variation in the data.

Each replicate dataset is run with several seeds, and every method sees
exactly the same replicate datasets. In statistics this is a nested design:
seeds are nested within replicates.
"""

import re

import numpy as np
import pandas as pd


def natural_sort(values):
    """Sort so that 'P2' comes before 'P10'."""

    def key(text):
        return [int(piece) if piece.isdigit() else piece for piece in re.split(r"(\d+)", str(text))]

    return sorted(values, key=key)


def slug(text):
    """A version of ``text`` that is safe to use in a file name."""
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")


def stratified_sample(labels, n_keep, rng):
    """Pick ``n_keep`` positions so that label proportions stay the same.

    Every label keeps at least one cell, so no cell type disappears.
    """
    labels = np.asarray(labels)
    fraction = n_keep / labels.size
    chosen = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        n_label = max(1, int(round(members.size * fraction)))
        chosen.append(rng.choice(members, size=min(n_label, members.size), replace=False))
    return np.sort(np.concatenate(chosen))


def assign_replicates(obs, cfg, rng):
    """Split the cells into replicate datasets.

    ``obs`` needs the columns "cell_type" and "group". Returns a dictionary
    ``{replicate id: positions of its cells in obs}`` and a small table that
    describes each replicate.
    """
    design = cfg["design"]
    labels = obs["cell_type"].to_numpy()
    cap = design["cells_per_replicate"]
    replicates = {}
    description = []

    if design["mode"] == "by_group":
        groups = natural_sort(obs["group"].unique())
        if design["n_replicates"]:
            groups = groups[: design["n_replicates"]]
        for index, group in enumerate(groups):
            positions = np.flatnonzero(obs["group"].to_numpy() == group)
            if cap and positions.size > cap:
                if design["stratified"]:
                    positions = positions[stratified_sample(labels[positions], cap, rng)]
                else:
                    positions = np.sort(rng.choice(positions, size=cap, replace=False))
            replicate = f"rep{index:02d}"
            replicates[replicate] = positions
            description.append({"replicate": replicate, "group": group, "n_cells": positions.size})

    else:  # random_splits: disjoint random samples of the pooled dataset
        n_replicates = design["n_replicates"]
        pool = np.arange(obs.shape[0])
        if cap:
            if cap * n_replicates > pool.size:
                raise ValueError(
                    f"{n_replicates} disjoint replicates of {cap} cells need {cap * n_replicates} cells, "
                    f"but only {pool.size} are available"
                )
            if design["stratified"]:
                pool = pool[stratified_sample(labels[pool], cap * n_replicates, rng)]
            else:
                pool = np.sort(rng.choice(pool, size=cap * n_replicates, replace=False))

        parts = [[] for _ in range(n_replicates)]
        if design["stratified"]:
            # Deal the cells of each type out like playing cards, so every
            # replicate gets the same number of each type (give or take one).
            start = 0
            for label in np.unique(labels[pool]):
                members = rng.permutation(pool[labels[pool] == label])
                for i, position in enumerate(members):
                    parts[(start + i) % n_replicates].append(position)
                start += members.size
        else:
            shuffled = rng.permutation(pool)
            for i, position in enumerate(shuffled):
                parts[i % n_replicates].append(position)

        for index, positions in enumerate(parts):
            replicate = f"rep{index:02d}"
            replicates[replicate] = np.sort(np.array(positions, dtype=int))
            description.append({"replicate": replicate, "group": "random split", "n_cells": len(positions)})

    return replicates, pd.DataFrame(description)


def seed_value(base_seed, replicate_index, seed_index, variant_index=0):
    """A seed that is different for every run in the whole experiment.

    No seed is ever reused across replicates, so "seed 2 of replicate 0" and
    "seed 2 of replicate 1" have nothing in common. That is what makes the
    seeds nested within replicates.
    """
    return base_seed + 100000 * variant_index + 1000 * replicate_index + seed_index


def main_design(replicate_ids, cfg):
    """One row per (replicate dataset, seed) of the main experiment."""
    rows = []
    for replicate_index, replicate in enumerate(replicate_ids):
        for seed_index in range(cfg["design"]["seeds_per_replicate"]):
            rows.append(
                {
                    "design": "main",
                    "dataset_id": replicate,
                    "replicate": replicate,
                    "seed_index": seed_index,
                    "seed": seed_value(cfg["design"]["base_seed"], replicate_index, seed_index),
                    "target_type": "",
                    "level": -1,
                }
            )
    return pd.DataFrame(rows)


def titration_design(replicate_labels, cfg, rng):
    """Datasets in which one abundant cell type is made artificially rare.

    ``replicate_labels`` maps each replicate id to a Series of cell type
    labels indexed by cell name. For every target type and every level L, all
    cells of the other types are kept and only L cells of the target type.
    The kept cells are nested: the 30 cells of level 30 are among the 100
    cells of level 100.

    Returns ``(design table, {dataset id: names of the cells to keep})``.
    """
    settings = cfg["titration"]
    rows = []
    keep_cells = {}
    variant_index = 0
    replicate_ids = list(replicate_labels)[: settings["n_replicates"]]
    for replicate in replicate_ids:
        replicate_index = list(replicate_labels).index(replicate)
        labels = replicate_labels[replicate]
        for target in settings["cell_types"]:
            target_cells = labels.index[labels.to_numpy() == target].to_numpy()
            other_cells = labels.index[labels.to_numpy() != target].to_numpy()
            order = rng.permutation(target_cells)
            for level in sorted(settings["levels"], reverse=True):
                variant_index += 1
                if level >= target_cells.size:
                    print(f"  titration: skipping {target} at {level} cells in {replicate} "
                          f"(only {target_cells.size} available)")
                    continue
                dataset_id = f"{replicate}__{slug(target)}__n{level}"
                keep = set(other_cells) | set(order[:level])
                # Keep the cells in their original order.
                keep_cells[dataset_id] = [name for name in labels.index if name in keep]
                for seed_index in range(settings["seeds_per_replicate"]):
                    rows.append(
                        {
                            "design": "titration",
                            "dataset_id": dataset_id,
                            "replicate": replicate,
                            "seed_index": seed_index,
                            "seed": seed_value(
                                cfg["design"]["base_seed"], replicate_index, seed_index, variant_index
                            ),
                            "target_type": target,
                            "level": level,
                        }
                    )
    columns = ["design", "dataset_id", "replicate", "seed_index", "seed", "target_type", "level"]
    return pd.DataFrame(rows, columns=columns), keep_cells
