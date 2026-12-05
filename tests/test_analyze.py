"""The analyze step and the figures, on a made-up metrics table.

The table is built so the answer is known: method "stable" has no seed
variation, method "shaky" has seed variation that is larger for rare types.
The analysis must find exactly that.
"""

import os

import numpy as np
import pandas as pd
import pytest
import yaml

from stability import config
from stability.analyze import analyze
from stability.config import paths

TYPES = {"common_a": 800, "common_b": 600, "common_c": 500, "common_d": 400,
         "rare_a": 12, "rare_b": 15, "rare_c": 20}


@pytest.fixture
def cfg(tmp_path):
    settings = {
        "work_dir": str(tmp_path / "work"),
        "stats": {"reference_method": "stable", "compare_methods": ["shaky"], "n_bootstrap": 50},
        "figures": {"methods": ["stable", "shaky"], "formats": ["png"], "dpi": 60},
        "methods": {"pca_concat": {"enabled": False}, "noise_control": {"enabled": False}},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings))
    cfg = config.load_config(str(path))
    out = paths(cfg)
    os.makedirs(out["tables"], exist_ok=True)
    os.makedirs(out["data"], exist_ok=True)

    total = sum(TYPES.values())
    pd.DataFrame({"cell_type": list(TYPES), "n_cells": list(TYPES.values()),
                  "fraction": [n / total for n in TYPES.values()],
                  "rare": [n / total < 0.01 for n in TYPES.values()]}).to_csv(out["cell_types"], index=False)

    rng = np.random.default_rng(0)
    rows, overlap = [], []
    for replicate in range(5):
        rep = f"rep{replicate}"
        offset = rng.normal(0, 0.02)
        for seed in range(4):
            for method in ("stable", "shaky"):
                for cell_type, n in TYPES.items():
                    rare = cell_type.startswith("rare")
                    noise = 0.0 if method == "stable" else rng.normal(0, 0.10 if rare else 0.02)
                    for metric in ("purity", "purity_matched"):
                        rows.append({"design": "main", "method": method, "dataset_id": rep, "replicate": rep,
                                     "seed": 1000 * replicate + seed, "target_type": "", "level": -1,
                                     "cell_type": cell_type, "n_cells": n, "metric": metric,
                                     "value": float(np.clip(0.8 + offset + noise, 0, 1))})
            for method in ("stable", "shaky"):
                for cell_type, n in TYPES.items():
                    overlap.append({"design": "main", "method": method, "dataset_id": rep, "replicate": rep,
                                    "target_type": "", "level": -1, "seed_a": seed, "seed_b": seed + 1,
                                    "cell_type": cell_type, "n_cells": n,
                                    "value": 1.0 if method == "stable" else rng.uniform(0.2, 0.6)})
    pd.DataFrame(rows).to_csv(os.path.join(out["tables"], "metrics_main.csv"), index=False)
    pd.DataFrame(overlap).to_csv(os.path.join(out["tables"], "overlap_main.csv"), index=False)
    return cfg


def test_analyze_finds_the_built_in_answer(cfg):
    results = analyze(cfg, "main")
    variability = results["variability"]
    raw = variability[(variability["scale"] == "raw") & (variability["metric"] == "purity_matched")]
    assert (raw.loc[raw["method"] == "stable", "sd_seed"] == 0).all()
    shaky = raw[raw["method"] == "shaky"]
    assert shaky.loc[shaky["rare"], "sd_seed"].median() > 2 * shaky.loc[~shaky["rare"], "sd_seed"].median()

    tests = results["methods_by_type"]
    row = tests[(tests["scale"] == "raw") & (tests["metric"] == "purity_matched")
                & (tests["statistic"] == "sd_seed") & (tests["cell_types"] == "abundant")].iloc[0]
    assert row["n_a_larger"] == 4 and row["n_b_larger"] == 0

    boot = results["bootstrap"]
    row = boot[(boot["scale"] == "raw") & (boot["metric"] == "purity_matched")
               & (boot["statistic"] == "sd_seed")].iloc[0]
    assert row["ci_low"] > 0


def test_analyze_writes_summary_and_figures(cfg):
    analyze(cfg, "main")
    out = paths(cfg)
    summary = open(os.path.join(out["tables"], "summary_main.md")).read()
    assert "Hypothesis 1" in summary and "Hypothesis 2" in summary
    for name in ("fig1_seed_sd_vs_abundance", "fig2_variance_split", "fig3_method_pairs",
                 "fig4_bootstrap", "fig5_overlap_vs_abundance"):
        assert os.path.exists(os.path.join(out["figures"], f"{name}.png")), name
