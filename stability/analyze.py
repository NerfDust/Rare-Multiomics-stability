"""Step 4 of the pipeline: statistics, a short written summary, and figures.

Reads the tables written by the evaluate step and writes, under tables/:

    cell_types_<design>.csv            which cell types were analysed, and why others were not
    variability_<design>.csv           seed / replicate / total SD per (scale, metric, method, cell type)
    seed_sd_<design>.csv               seed SD within each single replicate dataset
    methods_by_type_<design>.csv       method comparison, cell type as the unit (main test)
    methods_by_replicate_<design>.csv  method comparison, replicate dataset as the unit
    bootstrap_<design>.csv             cluster-bootstrap intervals for method differences (rare types)
    rare_vs_abundant_<design>.csv      is variability related to abundance, within each method?
    overlap_by_type_<design>.csv       neighbour overlap between seeds, per method and cell type
    overlap_tests_<design>.csv         rare vs abundant tests on neighbour overlap
    brown_forsythe_<design>.csv        supplementary per-cell-type spread tests
    controls_<design>.csv              sanity checks on the two control methods
    titration_<design>.csv             (titration design only) SD at each level of rarity

plus summary_<design>.md, a plain-language summary of the main numbers, and
the figures (see figures.py).

The statistics themselves live in stats.py. This module only feeds them the
right tables and saves what comes out.
"""

import copy
import os

import numpy as np
import pandas as pd

from . import stats
from .config import paths
from .methods import display_name

# Metric used for the headline numbers in the summary. Chosen because it is
# the purity score that does not depend on how many cells a type has.
HEADLINE_METRIC = "purity_matched"


def _read(path, what):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run the 'evaluate' step first ({what}).")
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _save(table, folder, name, design_name):
    path = os.path.join(folder, f"{name}_{design_name}.csv")
    table.to_csv(path, index=False)
    print(f"  {os.path.basename(path):34s} {len(table):>7,} rows")
    return path


def load_inputs(cfg, design_name):
    """The metrics table, the overlap table (or None) and the cell type table."""
    out = paths(cfg)
    metrics = _read(os.path.join(out["tables"], f"metrics_{design_name}.csv"), "metrics table")
    overlap_path = os.path.join(out["tables"], f"overlap_{design_name}.csv")
    overlap = _read(overlap_path, "overlap table") if os.path.exists(overlap_path) else None
    cell_types = _read(out["cell_types"], "cell type table")
    for table in (metrics, overlap, cell_types):
        if table is not None:
            table["cell_type"] = table["cell_type"].astype(str)
    cell_types["rare"] = cell_types["rare"].astype(str).str.lower().isin(["true", "1"])
    for table in (metrics, overlap):
        if table is not None:
            table["replicate"] = table["replicate"].astype(str)
    return metrics, overlap, cell_types


def control_checks(variability):
    """Do the two control methods behave as they must?

    pca_concat has no randomness at all, so its seed SD must be zero.
    noise_control adds seed-dependent noise, so its seed SD must be clearly
    above zero. If either fails, something in the pipeline (seeding, caching,
    scoring) is broken and the other results cannot be trusted.
    """
    rows = []
    raw = variability[variability["scale"] == "raw"]
    for method, must_be_zero in (("pca_concat", True), ("noise_control", False)):
        part = raw[raw["method"] == method]
        if part.empty:
            continue
        for metric, table in part.groupby("metric", sort=True):
            largest = float(table["sd_seed"].max())
            median = float(table["sd_seed"].median())
            passed = largest < 1e-9 if must_be_zero else median > 1e-6
            rows.append({
                "method": method, "metric": metric,
                "expectation": "seed SD = 0" if must_be_zero else "seed SD > 0",
                "median_sd_seed": median, "max_sd_seed": largest, "passed": bool(passed),
            })
    return pd.DataFrame(rows)


def _markdown(table, floatfmt=".4f"):
    """A pandas table as a markdown table, without needing the tabulate package."""
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "n/a" if np.isnan(value) else format(value, floatfmt)
        return str(value)

    header = "| " + " | ".join(str(c) for c in table.columns) + " |"
    rule = "|" + "|".join("---" for _ in table.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def _fmt(value, digits=3):
    return "n/a" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def _p(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def write_summary(results, cfg, design_name, path):
    """A short markdown file with the numbers a reader looks for first."""
    lines = [f"# Summary: {design_name} design", ""]
    lines.append("Generated by `python run.py analyze`. All numbers are on the raw score scale "
                 f"unless noted; the headline metric is `{HEADLINE_METRIC}`. "
                 "Check that conclusions also hold on the arcsine scale "
                 "(same tables, `scale = arcsine`).")
    lines.append("")

    overview = results.get("cell_types")
    if overview is not None:
        analysed = overview[overview["analysed"]]
        lines += ["## Cell types", "",
                  f"{len(analysed)} of {len(overview)} cell types analysed, "
                  f"{int(analysed['rare'].sum())} of them rare "
                  f"(under {cfg['rarity']['rare_max_fraction']:.1%} of cells). "
                  f"A type is analysed if it has at least {cfg['rarity']['min_cells']} cells "
                  f"in at least {cfg['rarity']['min_replicates']} replicate datasets.", ""]
        dropped = overview[~overview["analysed"]]
        if len(dropped):
            lines.append("Not analysed (too few cells): " + ", ".join(dropped["cell_type"]) + ".")
            lines.append("")

    controls = results.get("controls")
    if controls is not None and len(controls):
        lines += ["## Control methods", ""]
        if controls["passed"].all():
            lines.append("Both controls behave as expected: the deterministic baseline has zero "
                         "seed-to-seed spread and the noisy control has clearly more than zero.")
        else:
            lines.append("**WARNING: a control check failed. Do not interpret the results below "
                         "until this is understood.**")
        lines += ["", _markdown(controls, ".4f"), ""]

    variability = results.get("variability")
    if variability is not None and len(variability):
        part = variability[(variability["scale"] == "raw") & (variability["metric"] == HEADLINE_METRIC)]
        if len(part):
            table = (part.assign(group=np.where(part["rare"], "rare", "abundant"))
                     .groupby(["method", "group"])[["mean", "sd_seed", "sd_replicate", "sd_total", "seed_share"]]
                     .median().reset_index())
            table["method"] = table["method"].map(display_name)
            lines += ["## Run-to-run variability (median over cell types)", "",
                      "`sd_seed`: spread between seeds on the same cells. `sd_replicate`: spread "
                      "between datasets beyond that. `seed_share`: the seed's share of the "
                      "total run-to-run variance.", "",
                      _markdown(table, ".4f"), ""]

    by_type = results.get("methods_by_type")
    if by_type is not None and len(by_type):
        part = by_type[(by_type["scale"] == "raw") & (by_type["metric"] == HEADLINE_METRIC)
                       & (by_type["statistic"] == "sd_seed")]
        if len(part):
            lines += ["## Hypothesis 1: do methods differ in seed-to-seed spread?", "",
                      "Paired Wilcoxon signed-rank test over cell types, Holm-corrected over method pairs.", ""]
            for row in part.itertuples():
                lines.append(
                    f"- {display_name(row.method_a)} vs {display_name(row.method_b)}, {row.cell_types} types "
                    f"(n = {row.n_cell_types}): median difference {_fmt(row.median_difference, 4)}, "
                    f"{display_name(row.method_a)} larger in {row.n_a_larger}, smaller in {row.n_b_larger}; "
                    f"p = {_p(row.p_value)}, Holm p = {_p(row.p_holm)}")
            lines.append("")

    boot = results.get("bootstrap")
    if boot is not None and len(boot):
        part = boot[(boot["scale"] == "raw") & (boot["metric"] == HEADLINE_METRIC) & (boot["statistic"] == "sd_seed")]
        if len(part):
            lines += ["Cluster-bootstrap 95% intervals (rare types, replicates resampled):", ""]
            for row in part.itertuples():
                lines.append(f"- {display_name(row.method_a)} minus {display_name(row.method_b)}: "
                             f"{_fmt(row.median_difference, 4)} [{_fmt(row.ci_low, 4)}, {_fmt(row.ci_high, 4)}]"
                             f" ({row.n_replicates} replicates)")
            lines.append("")

    rare = results.get("rare_vs_abundant")
    if rare is not None and len(rare):
        part = rare[(rare["scale"] == "raw") & (rare["metric"] == HEADLINE_METRIC) & (rare["statistic"] == "sd_seed")]
        if len(part):
            lines += ["## Hypothesis 2: are rare types less stable than abundant ones?", "",
                      "Spearman correlation between log abundance and seed SD (negative = rarer varies more), "
                      "and Mann-Whitney U test rare vs abundant.", ""]
            for row in part.itertuples():
                lines.append(
                    f"- {display_name(row.method)}: median seed SD rare {_fmt(row.median_rare, 4)} "
                    f"(n = {row.n_rare}) vs abundant {_fmt(row.median_abundant, 4)} (n = {row.n_abundant}); "
                    f"rho = {_fmt(row.spearman_rho, 2)} (p = {_p(row.spearman_p)}), "
                    f"Mann-Whitney p = {_p(row.mann_whitney_p)}")
            lines.append("")

    overlap = results.get("overlap_tests")
    if overlap is not None and len(overlap):
        lines += ["## Neighbour overlap between seeds (label-free)", "",
                  _markdown(overlap.assign(method=overlap["method"].map(display_name)), ".3f"), ""]

    titration = results.get("titration")
    if titration is not None and len(titration):
        part = titration[(titration["scale"] == "raw") & (titration["metric"] == HEADLINE_METRIC)]
        if len(part):
            table = part.pivot_table(index=["target_type", "cells_kept"], columns="method",
                                     values="sd_seed").reset_index()
            table.columns = [display_name(c) if c not in ("target_type", "cells_kept") else c for c in table.columns]
            lines += ["## Titration: seed SD of the target type as it is made rarer", "",
                      _markdown(table, ".4f"), ""]

    n_reps = results.get("n_replicates")
    if n_reps is not None and n_reps < 8:
        lines += ["## Caution", "",
                  f"Only {n_reps} replicate datasets. With so few, the smallest possible Wilcoxon "
                  "p-value over replicates is large and bootstrap intervals are rough. Treat the "
                  "tests as descriptive.", ""]

    with open(path, "w") as handle:
        handle.write("\n".join(lines))
    print(f"  {os.path.basename(path)}")


def analyze(cfg, design_name="main", make_figures=True):
    """Run every analysis for one design and save the results."""
    out = paths(cfg)
    os.makedirs(out["tables"], exist_ok=True)
    folder = out["tables"]
    metrics, overlap, cell_types = load_inputs(cfg, design_name)
    results = {}
    print(f"Analysing design '{design_name}': {metrics['method'].nunique()} methods, "
          f"{metrics['dataset_id'].nunique()} datasets")

    # The titration design has its own (usually small) number of replicates,
    # and the target type is deliberately below the usual cut-offs.
    run_cfg = cfg
    if design_name == "titration":
        run_cfg = copy.deepcopy(cfg)
        run_cfg["rarity"]["min_replicates"] = 1
        run_cfg["rarity"]["min_cells"] = min(cfg["rarity"]["min_cells"], min(cfg["titration"]["levels"]))

    clean, overview = stats.clean_metrics(metrics, cell_types, run_cfg)
    if clean.empty:
        raise RuntimeError("No scores left after filtering. Lower rarity.min_cells or rarity.min_replicates, "
                           "or check that the evaluate step produced scores.")
    results["cell_types"] = overview
    results["n_replicates"] = int(clean["replicate"].nunique())
    print("Writing tables:")
    _save(overview, folder, "cell_types", design_name)

    if design_name == "titration":
        main_path = os.path.join(folder, "metrics_main.csv")
        if not os.path.exists(main_path):
            print("  NOTE: metrics_main.csv not found, so the titration table has no untouched level. "
                  "Evaluate the main design first to add it.")
            main_clean = clean.iloc[0:0]
        else:
            main_metrics, _, _ = load_inputs(cfg, "main")
            main_clean, _ = stats.clean_metrics(main_metrics, cell_types, run_cfg)
        results["titration"] = stats.titration_table(clean, main_clean)
        _save(results["titration"], folder, "titration", design_name)
    else:
        variability = stats.variability_table(clean)
        results["variability"] = variability
        _save(variability, folder, "variability", design_name)

        results["controls"] = control_checks(variability)
        if len(results["controls"]):
            _save(results["controls"], folder, "controls", design_name)
            failed = results["controls"][~results["controls"]["passed"]]
            for row in failed.itertuples():
                print(f"  WARNING: control check failed: {row.method} / {row.metric}: expected "
                      f"{row.expectation}, median {row.median_sd_seed:.2e}, max {row.max_sd_seed:.2e}")

        seed_sd = stats.seed_sd_by_replicate(clean)
        _save(seed_sd, folder, "seed_sd", design_name)

        pairs = stats.method_pairs(cfg, set(clean["method"]))
        if pairs:
            results["methods_by_type"] = stats.compare_methods_across_types(variability, pairs)
            _save(results["methods_by_type"], folder, "methods_by_type", design_name)
            results["methods_by_replicate"] = stats.compare_methods_across_replicates(seed_sd, pairs)
            _save(results["methods_by_replicate"], folder, "methods_by_replicate", design_name)
            if clean["rare"].any() and results["n_replicates"] >= 2:
                boot = [stats.bootstrap_differences(clean, pairs, cfg["stats"]["n_bootstrap"],
                                                    cfg["stats"]["bootstrap_seed"], scale)
                        for scale in stats.SCALES]
                results["bootstrap"] = pd.concat(boot, ignore_index=True)
                _save(results["bootstrap"], folder, "bootstrap", design_name)
            else:
                print("  (no rare cell types analysed: bootstrap skipped)")
        else:
            print("  (fewer than two of the compared methods have results: method tests skipped)")

        results["rare_vs_abundant"] = stats.rare_vs_abundant(variability)
        _save(results["rare_vs_abundant"], folder, "rare_vs_abundant", design_name)

        compared = [m for m in [cfg["stats"]["reference_method"], *cfg["stats"]["compare_methods"]]
                    if m in set(clean["method"])]
        if len(compared) >= 2:
            results["brown_forsythe"] = pd.concat(
                [stats.brown_forsythe(clean, compared, scale) for scale in stats.SCALES], ignore_index=True)
            _save(results["brown_forsythe"], folder, "brown_forsythe", design_name)

    if overlap is not None and len(overlap):
        # Same cell types as the label-based analysis, so the numbers are comparable.
        analysed = set(overview.loc[overview["analysed"], "cell_type"])
        overlap = overlap[overlap["cell_type"].isin(analysed)]
        by_type, tests = stats.overlap_summary(overlap, cell_types, run_cfg)
        results["overlap_by_type"], results["overlap_tests"] = by_type, tests
        _save(by_type, folder, "overlap_by_type", design_name)
        _save(tests, folder, "overlap_tests", design_name)

    write_summary(results, cfg, design_name, os.path.join(folder, f"summary_{design_name}.md"))

    if make_figures:
        from .figures import make_figures as draw
        draw(cfg, design_name, results)
    return results
