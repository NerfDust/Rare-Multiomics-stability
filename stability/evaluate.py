"""Step 3 of the pipeline: score every finished run.

Writes two tidy tables (one row per observation) under tables/:

    metrics_<design>.csv   one row per (run, cell type, metric)
    overlap_<design>.csv   one row per (pair of runs on the same dataset, cell type)

Scoring a run is saved inside the run's folder, so running this step again
only scores the runs that are new.
"""

import hashlib
import itertools
import json
import os

import numpy as np
import pandas as pd

from .config import enabled_methods, paths
from .metrics import overlap_by_type, score_run
from .prepare import load_design
from .runner import dataset_cells_file, is_done, run_folder


def _settings_tag(cfg):
    """A short code that changes whenever a setting that affects the scores changes."""
    relevant = {"metrics": cfg["metrics"], "k": cfg["neighbors"]["k"]}
    return hashlib.md5(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:8]


def evaluate(cfg, design_name="main", methods=None, force=False):
    out = paths(cfg)
    os.makedirs(out["tables"], exist_ok=True)
    design = load_design(cfg, design_name)
    methods = methods or enabled_methods(cfg)
    tag = _settings_tag(cfg)

    labels_cache = {}

    def labels_of(dataset_id):
        if dataset_id not in labels_cache:
            cells = pd.read_csv(dataset_cells_file(cfg, design_name, dataset_id), keep_default_na=False)
            labels_cache[dataset_id] = cells["cell_type"].astype(str).to_numpy()
        return labels_cache[dataset_id]

    # ----- label-based scores, one run at a time --------------------------------
    tables = []
    n_scored = n_missing = 0
    for method in methods:
        for run in design.itertuples():
            folder = run_folder(cfg, design_name, method, run.dataset_id, run.seed)
            if not is_done(folder):
                n_missing += 1
                continue
            saved = os.path.join(folder, f"metrics_{tag}.csv")
            if os.path.exists(saved) and not force:
                scores = pd.read_csv(saved, keep_default_na=False, na_values=[""])
            else:
                knn = np.load(os.path.join(folder, "knn.npy"))
                scores = score_run(knn, labels_of(run.dataset_id), run.dataset_id, cfg)
                scores.to_csv(saved, index=False)
                n_scored += 1
            scores.insert(0, "level", run.level)
            scores.insert(0, "target_type", run.target_type)
            scores.insert(0, "seed", run.seed)
            scores.insert(0, "replicate", run.replicate)
            scores.insert(0, "dataset_id", run.dataset_id)
            scores.insert(0, "method", method)
            scores.insert(0, "design", design_name)
            tables.append(scores)

    if not tables:
        raise RuntimeError("No finished runs to score. Run the 'integrate' step first.")
    metrics = pd.concat(tables, ignore_index=True)
    metrics_path = os.path.join(out["tables"], f"metrics_{design_name}.csv")
    metrics.to_csv(metrics_path, index=False)
    print(f"Scored {n_scored} new runs ({n_missing} runs not finished yet).")
    print(f"Wrote {metrics_path}  ({len(metrics):,} rows)")

    # ----- neighbour overlap between seeds on the same dataset -------------------
    overlaps = []
    for method in methods:
        for dataset_id, rows in design.groupby("dataset_id", sort=False):
            done = [run for run in rows.itertuples()
                    if is_done(run_folder(cfg, design_name, method, dataset_id, run.seed))]
            tables_knn = {run.seed: np.load(os.path.join(
                run_folder(cfg, design_name, method, dataset_id, run.seed), "knn.npy")) for run in done}
            for run_a, run_b in itertools.combinations(done, 2):
                table = overlap_by_type(tables_knn[run_a.seed], tables_knn[run_b.seed], labels_of(dataset_id))
                table.insert(0, "seed_b", run_b.seed)
                table.insert(0, "seed_a", run_a.seed)
                table.insert(0, "level", run_a.level)
                table.insert(0, "target_type", run_a.target_type)
                table.insert(0, "replicate", run_a.replicate)
                table.insert(0, "dataset_id", dataset_id)
                table.insert(0, "method", method)
                table.insert(0, "design", design_name)
                overlaps.append(table)
    if overlaps:
        overlap = pd.concat(overlaps, ignore_index=True)
        overlap_path = os.path.join(out["tables"], f"overlap_{design_name}.csv")
        overlap.to_csv(overlap_path, index=False)
        print(f"Wrote {overlap_path}  ({len(overlap):,} rows)")
    return metrics
