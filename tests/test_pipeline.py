"""The whole pipeline on tiny simulated data, with the two fast methods only.

Takes under a minute. It checks that the steps fit together and that the
control methods behave: pca_concat has zero seed variation, noise_control has
clearly more than zero. The slow methods are covered by config_smoke.yaml.
"""

import os

import pandas as pd
import yaml

from stability import config
from stability.analyze import analyze
from stability.config import paths
from stability.evaluate import evaluate
from stability.prepare import prepare
from stability.runner import run_design


def test_pipeline_end_to_end(tmp_path):
    settings = {
        "work_dir": str(tmp_path / "work"),
        "dataset": {"name": "synthetic", "synthetic": {"n_cells": 2400, "n_genes": 400, "n_donors": 3, "seed": 3}},
        "design": {"seeds_per_replicate": 2},
        "rarity": {"min_cells": 5},
        "preprocessing": {"n_top_genes": 200},
        "metrics": {"cluster_resolutions": [0.5, 1.0]},
        "methods": {"wnn": {"enabled": False}, "totalvi": {"enabled": False}, "scmodal": {"enabled": False}},
        "stats": {"reference_method": "pca_concat", "compare_methods": ["noise_control"], "n_bootstrap": 20},
        "figures": {"methods": ["pca_concat", "noise_control"], "formats": ["png"], "dpi": 60},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings))
    cfg = config.load_config(str(path))

    prepare(cfg)
    finished, failed = run_design(cfg, "main")
    assert failed == 0 and finished == 2 * 3 * 2
    # Running again does nothing: finished runs are skipped.
    assert run_design(cfg, "main") == (0, 0)

    evaluate(cfg, "main")
    results = analyze(cfg, "main")
    controls = results["controls"]
    assert len(controls) == 8 and controls["passed"].all(), controls

    summary = os.path.join(paths(cfg)["tables"], "summary_main.md")
    assert "control check failed" not in open(summary).read()
    assert len(pd.read_csv(os.path.join(paths(cfg)["tables"], "variability_main.csv")))
