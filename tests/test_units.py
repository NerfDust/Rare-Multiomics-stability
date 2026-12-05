"""Fast checks of the building blocks. Run with:  pytest -q

Each test checks one property that the thesis relies on, using small inputs
whose correct answer is known by hand.
"""

import os

import numpy as np
import pandas as pd
import pytest
import yaml

from stability import config, design, metrics, neighbors, stats
from stability.data import check_raw_counts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ----- config ----------------------------------------------------------------
def test_both_shipped_configs_load():
    for name in ("config_smoke.yaml", "config_hao.yaml"):
        cfg = config.load_config(os.path.join(ROOT, name))
        assert os.path.isabs(cfg["work_dir"])


def test_unknown_setting_is_an_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"design": {"seeds_per_replicat": 3}}))
    with pytest.raises(KeyError, match="seeds_per_replicat"):
        config.load_config(str(path))


def test_one_seed_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"design": {"seeds_per_replicate": 1}}))
    with pytest.raises(ValueError):
        config.load_config(str(path))


# ----- design ----------------------------------------------------------------
def test_seeds_are_never_reused_across_replicates():
    cfg = config.load_config(os.path.join(ROOT, "config_smoke.yaml"))
    table = design.main_design(["a", "b", "c"], cfg)
    assert table["seed"].is_unique
    assert len(table) == 3 * cfg["design"]["seeds_per_replicate"]


def test_stratified_sample_keeps_every_type():
    labels = np.array(["big"] * 990 + ["rare"] * 10)
    chosen = design.stratified_sample(labels, 100, np.random.default_rng(0))
    kept = pd.Series(labels[chosen]).value_counts()
    assert kept["rare"] == 1 and kept["big"] == 99


# ----- neighbours ------------------------------------------------------------
def test_knn_excludes_self_and_finds_nearest():
    points = np.array([[0.0], [1.0], [10.0], [11.0], [12.0]])
    knn = neighbors.knn_from_embedding(points, k=1)
    assert knn[:, 0].tolist() == [1, 0, 3, 2, 3]


# ----- metrics ---------------------------------------------------------------
def test_purity_is_one_when_types_are_separated():
    labels = np.array(["a"] * 5 + ["b"] * 5)
    points = np.r_[np.arange(5), 100 + np.arange(5)][:, None].astype(float)
    knn = neighbors.knn_from_embedding(points, k=3)
    codes, _ = metrics.encode_labels(labels)
    assert np.allclose(metrics.per_cell_purity(knn, codes), 1.0)


def test_purity_of_small_type_can_still_be_perfect():
    # A type of 3 cells can have at most 2 same-type neighbours out of k = 4.
    labels = np.array(["small"] * 3 + ["big"] * 10)
    points = np.r_[np.arange(3), 100 + np.arange(10)][:, None].astype(float)
    knn = neighbors.knn_from_embedding(points, k=4)
    codes, names = metrics.encode_labels(labels)
    purity = metrics.per_cell_purity(knn, codes)
    assert np.allclose(purity[codes == list(names).index("small")], 1.0)


def test_overlap_of_identical_and_disjoint_tables():
    a = np.array([[1, 2], [0, 2], [0, 1]])
    b = np.array([[3, 4], [3, 4], [3, 4]])
    assert np.allclose(metrics.neighbour_overlap(a, a), 1.0)
    assert np.allclose(metrics.neighbour_overlap(a, b), 0.0)


# ----- statistics ------------------------------------------------------------
def test_variance_components_recover_known_values():
    # Two replicates, seeds differ by +-1 within each, replicate means 0 and 10.
    values = np.array([-1.0, 1.0, 9.0, 11.0])
    groups = np.array(["r1", "r1", "r2", "r2"])
    parts = stats.variance_components(values, groups)
    assert parts["sd_seed"] == pytest.approx(np.sqrt(2.0))
    # mean square between = 2 * 25 * 2 / 1 = 100; (100 - 2) / 2 = 49
    assert parts["sd_replicate"] == pytest.approx(7.0)


def test_variance_components_treat_round_off_as_zero():
    values = np.array([0.5, 0.5 + 1e-17, 0.7, 0.7])
    parts = stats.variance_components(values, ["a", "a", "b", "b"])
    assert parts["sd_seed"] == 0.0


def test_holm_correction():
    adjusted = stats.holm([0.01, 0.04, 0.03, np.nan])
    assert adjusted[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(adjusted[3])


# ----- data ------------------------------------------------------------------
def test_raw_count_check():
    import anndata as ad

    ad_counts = ad.AnnData(X=np.array([[0.0, 3.0], [1.0, 5.0]], dtype=np.float32))
    check_raw_counts(ad_counts)
    ad_normalised = ad.AnnData(X=np.array([[0.0, 1.3], [0.2, 2.5]], dtype=np.float32))
    with pytest.raises(ValueError, match="raw counts"):
        check_raw_counts(ad_normalised)
