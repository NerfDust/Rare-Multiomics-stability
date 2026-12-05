"""Step 2 of the pipeline: run every method on every dataset with every seed.

Each run is saved in its own folder:

    runs/<design>/<method>/<dataset id>__seed<seed>/
        knn.npy          the neighbour table (cells x k), the input to all metrics
        embedding.npy    the embedding, if the method has one
        extra.npz        other outputs of the method
        run.json         status, runtime, software versions, method details

The step can be stopped and started again at any time: finished runs are
skipped, failed runs are tried again.
"""

import json
import os
import platform
import subprocess
import time
import traceback
from importlib import metadata

import numpy as np
import pandas as pd

from .config import enabled_methods, paths
from .methods import get_method
from .neighbors import knn_from_embedding
from .prepare import load_design, load_design_dataset
from .preprocess import select_features

PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "anndata", "scanpy", "mudata", "muon",
            "scvi-tools", "torch", "leidenalg", "igraph", "umap-learn", "pynndescent"]


def software_versions(cfg):
    """Versions of everything that could influence a result."""
    versions = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    repo = cfg["methods"]["scmodal"]["repo_dir"]
    try:
        commit = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        versions["scMODAL"] = commit
    except Exception:
        versions["scMODAL"] = "unknown"
    return versions


def limit_threads():
    """Stop scanpy from asking for more CPU threads than the machine has."""
    import scanpy as sc

    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on every operating system
        available = os.cpu_count() or 1
    sc.settings.n_jobs = max(1, min(int(sc.settings.n_jobs), available))


def run_folder(cfg, design_name, method, dataset_id, seed):
    return os.path.join(paths(cfg)["runs"], design_name, method, f"{dataset_id}__seed{seed}")


def read_record(folder):
    path = os.path.join(folder, "run.json")
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        return json.load(handle)


def is_done(folder):
    record = read_record(folder)
    return record is not None and record.get("status") == "ok" and os.path.exists(os.path.join(folder, "knn.npy"))


def dataset_cells_file(cfg, design_name, dataset_id):
    return os.path.join(paths(cfg)["runs"], design_name, "datasets", f"{dataset_id}.csv")


def run_one(adata, method, seed, cfg, context, folder, record):
    """Run one method once and save its output. Never raises: failures are recorded."""
    os.makedirs(folder, exist_ok=True)
    k = cfg["neighbors"]["k"]
    started = time.time()
    try:
        result = get_method(method)(adata, seed, cfg["methods"][method], context)
        knn = result["knn"]
        if knn is None:
            knn = knn_from_embedding(result["embedding"], k)
        knn = np.asarray(knn, dtype=np.int32)
        if knn.shape != (adata.n_obs, k):
            raise RuntimeError(f"neighbour table has shape {knn.shape}, expected {(adata.n_obs, k)}")
        if (knn == np.arange(adata.n_obs)[:, None]).any():
            raise RuntimeError("a cell is listed as its own neighbour")

        np.save(os.path.join(folder, "knn.npy"), knn)
        if result["embedding"] is not None:
            np.save(os.path.join(folder, "embedding.npy"), np.asarray(result["embedding"], dtype=np.float32))
        if result["extra"]:
            np.savez_compressed(os.path.join(folder, "extra.npz"), **result["extra"])
        record.update(status="ok", info=result["info"])
    except KeyboardInterrupt:
        raise
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
    record["runtime_sec"] = round(time.time() - started, 1)
    with open(os.path.join(folder, "run.json"), "w") as handle:
        json.dump(record, handle, indent=2, default=str)
    return record


def run_design(cfg, design_name="main", methods=None, limit=None):
    """Run all (method, dataset, seed) combinations of a design that are not done yet."""
    out = paths(cfg)
    design = load_design(cfg, design_name)
    methods = methods or enabled_methods(cfg)
    limit_threads()

    links = pd.read_csv(out["links"]) if os.path.exists(out["links"]) else None
    scratch_dir = os.path.join(out["work"], "scratch")
    os.makedirs(scratch_dir, exist_ok=True)
    os.makedirs(os.path.dirname(dataset_cells_file(cfg, design_name, "x")), exist_ok=True)
    context = {"k": cfg["neighbors"]["k"], "links": links, "scratch_dir": scratch_dir}
    versions = software_versions(cfg)

    total = len(design) * len(methods)
    already = sum(is_done(run_folder(cfg, design_name, m, r.dataset_id, r.seed))
                  for r in design.itertuples() for m in methods)
    print(f"Design '{design_name}': {total} runs in total, {already} already done, {total - already} to do.")
    print(f"Methods: {', '.join(methods)}")

    finished = failed = 0
    for dataset_id, rows in design.groupby("dataset_id", sort=False):
        pending = [(row, method) for row in rows.itertuples() for method in methods
                   if not is_done(run_folder(cfg, design_name, method, dataset_id, row.seed))]
        if not pending:
            continue
        if limit is not None and finished + failed >= limit:
            break

        # Load the dataset once and choose its genes once: every method and
        # every seed on this dataset then works from the same input.
        adata = load_design_dataset(cfg, rows["replicate"].iloc[0], dataset_id)
        adata = select_features(adata, cfg)
        pd.DataFrame({"cell": adata.obs_names, "cell_type": adata.obs["cell_type"].astype(str).to_numpy()}
                     ).to_csv(dataset_cells_file(cfg, design_name, dataset_id), index=False)
        print(f"\nDataset {dataset_id}: {adata.n_obs:,} cells, "
              f"{int(adata.var['highly_variable'].sum()):,} highly variable genes")

        for row, method in pending:
            if limit is not None and finished + failed >= limit:
                break
            folder = run_folder(cfg, design_name, method, dataset_id, row.seed)
            record = {
                "design": design_name, "method": method, "dataset_id": dataset_id,
                "replicate": row.replicate, "seed": int(row.seed), "n_cells": int(adata.n_obs),
                "n_highly_variable_genes": int(adata.var["highly_variable"].sum()),
                "k": cfg["neighbors"]["k"], "settings": cfg["methods"][method],
                "versions": versions, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            print(f"  {method:14s} seed {row.seed:<7d} ... ", end="", flush=True)
            record = run_one(adata, method, int(row.seed), cfg, context, folder, record)
            if record["status"] == "ok":
                finished += 1
                print(f"ok ({record['runtime_sec']:.0f} s)", flush=True)
            else:
                failed += 1
                print(f"FAILED: {record['error']}", flush=True)

    print(f"\nThis session: {finished} runs finished, {failed} failed.")
    if failed:
        print("Failed runs are tried again the next time this step is run. "
              "The full error is in the run.json of each failed run.")
    return finished, failed


def status_table(cfg, design_name="main", methods=None):
    """Count finished, failed and missing runs per method."""
    design = load_design(cfg, design_name)
    methods = methods or enabled_methods(cfg)
    rows = []
    for method in methods:
        counts = {"ok": 0, "failed": 0, "not run": 0}
        seconds = []
        for run in design.itertuples():
            record = read_record(run_folder(cfg, design_name, method, run.dataset_id, run.seed))
            if record is None:
                counts["not run"] += 1
            elif record.get("status") == "ok":
                counts["ok"] += 1
                seconds.append(record.get("runtime_sec", np.nan))
            else:
                counts["failed"] += 1
        rows.append({"method": method, **counts,
                     "median_runtime_sec": float(np.median(seconds)) if seconds else np.nan})
    return pd.DataFrame(rows)
