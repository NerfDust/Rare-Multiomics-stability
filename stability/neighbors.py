"""Nearest-neighbour lists: the one thing every method is judged on.

The three methods produce different kinds of output. WNN gives a neighbour
graph and no embedding; totalVI and scMODAL give an embedding. To compare
them fairly, each method's output is reduced to the same object:

    knn[i, j] = index of the j-th nearest neighbour of cell i   (j = 0 is the nearest)

with exactly ``k`` neighbours per cell and the cell itself never included.
Everything in metrics.py is computed from this table and nothing else.
"""

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


def knn_from_embedding(embedding, k):
    """Exact k nearest neighbours (Euclidean distance) in an embedding.

    The search is exact on purpose. Approximate searches are faster but add
    their own randomness, and here any randomness must come from the
    integration method, not from the scoring.
    """
    embedding = np.asarray(embedding, dtype=np.float64)
    n_cells = embedding.shape[0]
    if n_cells <= k:
        raise ValueError(f"Need more than k={k} cells, got {n_cells}")
    search = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(embedding)
    _, found = search.kneighbors(embedding)

    knn = np.empty((n_cells, k), dtype=np.int32)
    for cell in range(n_cells):
        # The cell itself is normally its own nearest neighbour: drop it.
        # (With exact duplicates it may be missing; then the farthest is dropped.)
        others = found[cell][found[cell] != cell]
        knn[cell] = others[:k]
    return knn


def knn_from_distance_graph(distances, k):
    """Turn a sparse distance graph (one row per cell) into a neighbour table."""
    distances = sparse.csr_matrix(distances)
    n_cells = distances.shape[0]
    knn = np.empty((n_cells, k), dtype=np.int32)
    for cell in range(n_cells):
        start, stop = distances.indptr[cell], distances.indptr[cell + 1]
        neighbours = distances.indices[start:stop]
        values = distances.data[start:stop]
        not_self = neighbours != cell
        neighbours, values = neighbours[not_self], values[not_self]
        if neighbours.size < k:
            raise ValueError(f"Cell {cell} has only {neighbours.size} neighbours in the graph, need {k}")
        # Stable sort: ties keep the order in which the graph lists them.
        nearest_first = np.argsort(values, kind="stable")[:k]
        knn[cell] = neighbours[nearest_first]
    return knn


def knn_to_graph(knn):
    """Symmetric neighbour graph: i and j are linked if either lists the other."""
    n_cells, k = knn.shape
    rows = np.repeat(np.arange(n_cells), k)
    graph = sparse.csr_matrix((np.ones(n_cells * k, dtype=np.float32), (rows, knn.ravel())),
                              shape=(n_cells, n_cells))
    graph = graph.maximum(graph.T)
    return graph
