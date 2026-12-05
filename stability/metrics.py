"""How well is each cell type preserved in one run?

All scores are computed from the neighbour table of a run (see neighbors.py)
and the reference cell type labels. Each score is between 0 and 1, higher is
better, and there is one value per cell type.

purity          Of a cell's neighbours, what share has the cell's own type?
                Averaged over the cells of the type. For a type with fewer
                cells than neighbours, a perfect score is still 1, because the
                share is taken out of the neighbours it could possibly have.

purity_matched  The same, but averaged over a fixed random set of at most
                `matched_size` cells per type. A mean over 20 cells is noisier
                than a mean over 2,000 cells for purely arithmetic reasons;
                giving every type the same number of cells removes that.

knn_f1          Label every cell by a majority vote of its neighbours, then
                compute the F1 score of that labelling for each type. Asks:
                would this type survive automated annotation?

cluster_f1      Cluster the neighbour graph (Leiden) at several resolutions
                and take, for each type, the best F1 between the type and any
                single cluster. Asks: is there a cluster that IS this type?
                This is the "isolated label F1" idea from the scIB benchmark.

One more score compares two runs instead of scoring one:

overlap         For each cell, the Jaccard overlap between its neighbours in
                run A and in run B. It needs no labels at all.
"""

import zlib

import numpy as np
import pandas as pd
from scipy import sparse

from .neighbors import knn_to_graph

LABEL_METRICS = ["purity", "purity_matched", "knn_f1", "cluster_f1"]


def encode_labels(labels):
    """Turn label names into integer codes. Returns ``(codes, names)``."""
    names, codes = np.unique(np.asarray(labels).astype(str), return_inverse=True)
    return codes, names


def per_cell_purity(knn, codes):
    """For every cell, the share of its neighbours that have its own type.

    The share is taken out of the largest number of same-type neighbours the
    cell could have: k, or (cells of its type - 1) if the type is smaller
    than that. A cell that is the only one of its type gets NaN.
    """
    k = knn.shape[1]
    type_sizes = np.bincount(codes)
    same_type = (codes[knn] == codes[:, None]).sum(axis=1)
    most_possible = np.minimum(k, type_sizes[codes] - 1).astype(float)
    most_possible[most_possible == 0] = np.nan
    return same_type / most_possible


def mean_by_type(values, codes, n_types, use=None):
    """Average a per-cell value within each cell type (NaN if no cells)."""
    if use is None:
        use = np.ones(codes.size, dtype=bool)
    use = use & ~np.isnan(values)
    totals = np.bincount(codes[use], weights=values[use], minlength=n_types)
    counts = np.bincount(codes[use], minlength=n_types)
    return np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)


def matched_cells(codes, n_types, size, name):
    """Choose at most ``size`` cells of every type, the same ones every time.

    The choice depends only on ``name`` (the dataset id), so every method and
    every seed is scored on exactly the same cells of that dataset.
    """
    rng = np.random.default_rng(zlib.crc32(str(name).encode()))
    chosen = np.zeros(codes.size, dtype=bool)
    for t in range(n_types):
        members = np.flatnonzero(codes == t)
        if members.size > size:
            members = rng.choice(members, size=size, replace=False)
        chosen[members] = True
    return chosen


def knn_vote(knn, codes, n_types):
    """Predict each cell's type from a majority vote of its neighbours.

    A tie is decided in favour of the nearer neighbours: each vote carries a
    bonus far too small to matter unless the counts are exactly equal.
    """
    n_cells, k = knn.shape
    neighbour_types = codes[knn]
    votes = np.zeros((n_cells, n_types))
    rows = np.arange(n_cells)
    for rank in range(k):
        votes[rows, neighbour_types[:, rank]] += 1.0 + 1e-6 * (k - rank)
    return votes.argmax(axis=1)


def f1_by_type(true_codes, predicted_codes, n_types):
    """F1 score of each type: 2 x correct / (cells of the type + cells predicted as it)."""
    correct = np.bincount(true_codes[true_codes == predicted_codes], minlength=n_types)
    n_true = np.bincount(true_codes, minlength=n_types)
    n_predicted = np.bincount(predicted_codes, minlength=n_types)
    return 2 * correct / np.maximum(n_true + n_predicted, 1)


def cluster_f1(knn, codes, n_types, resolutions, seed=0):
    """Best match between each cell type and a single Leiden cluster.

    The clustering seed is fixed, so two runs with the same neighbour table
    get the same clusters: clustering adds no randomness of its own.
    """
    import igraph
    import leidenalg

    graph = knn_to_graph(knn)
    sources, targets = sparse.triu(graph, k=1).nonzero()
    network = igraph.Graph(n=graph.shape[0], edges=list(zip(sources.tolist(), targets.tolist())),
                           directed=False)
    type_sizes = np.bincount(codes, minlength=n_types)

    best = np.zeros(n_types)
    for resolution in resolutions:
        partition = leidenalg.find_partition(
            network,
            leidenalg.RBConfigurationVertexPartition,
            resolution_parameter=resolution,
            n_iterations=2,
            seed=seed,
        )
        membership = np.asarray(partition.membership)
        n_clusters = membership.max() + 1
        # overlap[t, c] = number of cells of type t in cluster c
        overlap = sparse.coo_matrix((np.ones(codes.size), (codes, membership)),
                                    shape=(n_types, n_clusters)).toarray()
        cluster_sizes = overlap.sum(axis=0)
        f1 = 2 * overlap / (type_sizes[:, None] + cluster_sizes[None, :])
        best = np.maximum(best, f1.max(axis=1))
    return best


def neighbour_overlap(knn_a, knn_b):
    """Per-cell Jaccard overlap between two neighbour tables of the same cells."""
    k = knn_a.shape[1]
    shared = (knn_a[:, :, None] == knn_b[:, None, :]).any(axis=2).sum(axis=1)
    return shared / (2 * k - shared)


def score_run(knn, labels, dataset_id, cfg):
    """All label-based scores of one run, as a table with one row per (cell type, metric)."""
    codes, names = encode_labels(labels)
    n_types = names.size
    type_sizes = np.bincount(codes, minlength=n_types)

    purity_per_cell = per_cell_purity(knn, codes)
    matched = matched_cells(codes, n_types, cfg["metrics"]["matched_size"], dataset_id)
    scores = {
        "purity": mean_by_type(purity_per_cell, codes, n_types),
        "purity_matched": mean_by_type(purity_per_cell, codes, n_types, use=matched),
        "knn_f1": f1_by_type(codes, knn_vote(knn, codes, n_types), n_types),
        "cluster_f1": cluster_f1(knn, codes, n_types, cfg["metrics"]["cluster_resolutions"]),
    }
    rows = []
    for metric in LABEL_METRICS:
        for t in range(n_types):
            rows.append({
                "cell_type": names[t],
                "n_cells": int(type_sizes[t]),
                "metric": metric,
                "value": float(scores[metric][t]),
            })
    return pd.DataFrame(rows)


def overlap_by_type(knn_a, knn_b, labels):
    """Mean neighbour overlap between two runs, for each cell type."""
    codes, names = encode_labels(labels)
    overlap = neighbour_overlap(knn_a, knn_b)
    means = mean_by_type(overlap, codes, names.size)
    sizes = np.bincount(codes, minlength=names.size)
    return pd.DataFrame({"cell_type": names, "n_cells": sizes, "value": means})
