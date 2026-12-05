"""Statistics: how much do the scores vary from run to run, and why?

The design is nested: several replicate datasets, several seeds on each.
So the variation of a score across runs has two parts:

    seed variation       same cells, different seed (the method's own randomness)
    replicate variation  different cells (another donor or another sample)

For every method, cell type and metric these two parts are estimated with a
one-way random-effects analysis of variance (replicate = random factor), and
reported as standard deviations in the units of the score:

    sd_seed       spread between seeds on the same dataset
    sd_replicate  spread between datasets beyond what seeds alone explain
    sd_total      spread of a single run = sqrt(sd_seed^2 + sd_replicate^2)

Hypothesis tests then compare these standard deviations
    between methods        (is one method less stable than another?)
    between cell types     (are rare types less stable than abundant ones?)

Two cautions built into the analysis:

  * Scores live between 0 and 1. A score near 0 or 1 has little room to move,
    so its spread is small for that reason alone. Every analysis is therefore
    repeated on the arcsine-square-root scale, which evens this out. A
    conclusion that holds on both scales is not an artefact of the boundaries.

  * Runs that share a dataset are not independent. Tests therefore never
    treat single runs as independent observations; the unit is the cell type
    or the replicate dataset.
"""

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

SCALES = ["raw", "arcsine"]
STATISTICS = ["sd_seed", "sd_replicate", "sd_total"]


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def to_scale(values, scale):
    """Leave scores as they are ("raw") or apply the arcsine-square-root transform."""
    values = np.asarray(values, dtype=float)
    if scale == "raw":
        return values
    if scale == "arcsine":
        return np.arcsin(np.sqrt(np.clip(values, 0.0, 1.0)))
    raise ValueError(f"Unknown scale '{scale}'")


def variance_components(values, groups):
    """Split the variance of ``values`` into within-group and between-group parts.

    ``groups`` says which replicate dataset each value belongs to. The
    estimates are the classical ANOVA (method of moments) estimators and also
    work when groups have different numbers of runs:

        mean square within  = sum over groups of squared deviations from the
                              group mean / (N - number of groups)
        mean square between = sum over groups of n_i * (group mean - grand mean)^2
                              / (number of groups - 1)
        seed variance       = mean square within
        replicate variance  = (mean square between - mean square within) / n0,
                              set to 0 if negative

    where n0 is the (adjusted) number of runs per group.
    """
    values = np.asarray(values, dtype=float)
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    sizes = np.bincount(index)
    n_groups = sizes.size
    n_values = values.size
    group_means = np.bincount(index, weights=values) / sizes
    grand_mean = values.mean() if n_values else np.nan

    df_within = n_values - n_groups
    df_between = n_groups - 1
    var_seed = np.nan
    var_replicate = np.nan
    if df_within > 0:
        var_seed = float(((values - group_means[index]) ** 2).sum() / df_within)
    if df_between > 0:
        ms_between = float((sizes * (group_means - grand_mean) ** 2).sum() / df_between)
        n0 = (n_values - (sizes**2).sum() / n_values) / df_between
        if df_within > 0:
            var_replicate = max(0.0, (ms_between - var_seed) / n0)
        else:
            # One run per group: seed and replicate variation cannot be told apart.
            var_replicate = np.nan

    # Floating-point round-off can leave variances like 1e-33 where the true
    # value is exactly 0. Treat those as 0, so that a method with no
    # randomness does not get a spurious ranking in the rank-based tests.
    tiny = 1e-20
    if not np.isnan(var_seed) and var_seed < tiny:
        var_seed = 0.0
    if not np.isnan(var_replicate) and var_replicate < tiny:
        var_replicate = 0.0

    var_total = var_seed + var_replicate if not (np.isnan(var_seed) or np.isnan(var_replicate)) else np.nan
    return {
        "mean": float(grand_mean),
        "sd_seed": float(np.sqrt(var_seed)) if not np.isnan(var_seed) else np.nan,
        "sd_replicate": float(np.sqrt(var_replicate)) if not np.isnan(var_replicate) else np.nan,
        "sd_total": float(np.sqrt(var_total)) if not np.isnan(var_total) else np.nan,
        "n_runs": int(n_values),
        "n_replicates": int(n_groups),
    }


def holm(p_values):
    """Holm's correction for testing several hypotheses at once.

    Sort the p-values, multiply the smallest by m, the next by m - 1, and so
    on, and never let an adjusted value be smaller than the one before it.
    Missing p-values stay missing and do not count towards m.
    """
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(p_values))
    if valid.size == 0:
        return adjusted
    order = valid[np.argsort(p_values[valid])]
    m = order.size
    running_max = 0.0
    for rank, position in enumerate(order):
        value = min(1.0, (m - rank) * p_values[position])
        running_max = max(running_max, value)
        adjusted[position] = running_max
    return adjusted


def paired_wilcoxon(differences):
    """Wilcoxon signed-rank test that the paired differences are centred on zero.

    Returns ``(p value, number of non-zero differences)``. With very few pairs
    the smallest possible p-value is large (0.125 for 4 pairs, 0.0625 for 5),
    so a non-significant result then says little.
    """
    differences = np.asarray(differences, dtype=float)
    differences = differences[~np.isnan(differences)]
    nonzero = int((differences != 0).sum())
    if nonzero == 0:
        return (1.0 if differences.size else np.nan), nonzero
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_value = scipy_stats.wilcoxon(differences, zero_method="wilcox", alternative="two-sided").pvalue
    return float(p_value), nonzero


# --------------------------------------------------------------------------
# From the tidy metrics table to a table of variability
# --------------------------------------------------------------------------
def clean_metrics(metrics, cell_types, cfg):
    """Keep the scores that can be analysed, and mark rare cell types.

    A cell type is scored in a dataset only if it has at least
    ``rarity.min_cells`` cells there, and it enters the analysis only if that
    holds in at least ``rarity.min_replicates`` replicate datasets.
    Returns ``(clean table, table of cell types and why any were dropped)``.
    """
    rarity = cfg["rarity"]
    table = metrics[(metrics["n_cells"] >= rarity["min_cells"]) & metrics["value"].notna()].copy()
    replicates_scored = table.groupby("cell_type")["replicate"].nunique()
    kept_types = replicates_scored.index[replicates_scored >= rarity["min_replicates"]]
    table = table[table["cell_type"].isin(kept_types)].copy()

    info = cell_types.set_index("cell_type")
    table["rare"] = table["cell_type"].map(info["rare"]).astype(bool)
    table["fraction"] = table["cell_type"].map(info["fraction"])

    overview = cell_types.copy()
    overview["replicates_scored"] = overview["cell_type"].map(replicates_scored).fillna(0).astype(int)
    overview["analysed"] = overview["cell_type"].isin(kept_types)
    return table, overview


def variability_table(clean):
    """Variance components for every (scale, metric, method, cell type)."""
    rows = []
    for (metric, method, cell_type), group in clean.groupby(["metric", "method", "cell_type"], sort=True):
        for scale in SCALES:
            parts = variance_components(to_scale(group["value"], scale), group["replicate"])
            total_variance = parts["sd_total"] ** 2
            rows.append({
                "scale": scale,
                "metric": metric,
                "method": method,
                "cell_type": cell_type,
                "rare": bool(group["rare"].iloc[0]),
                "fraction": float(group["fraction"].iloc[0]),
                "mean_cells": float(group["n_cells"].mean()),
                **parts,
                # Share of the run-to-run variance that is due to the seed alone.
                "seed_share": parts["sd_seed"] ** 2 / total_variance if total_variance > 0 else np.nan,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Hypothesis 1: do methods differ in run-to-run variability?
# --------------------------------------------------------------------------
def method_pairs(cfg, available):
    """Pairs of methods to compare: each method of interest against the reference, then among themselves."""
    reference = cfg["stats"]["reference_method"]
    others = [m for m in cfg["stats"]["compare_methods"] if m in available and m != reference]
    pairs = [(m, reference) for m in others] if reference in available else []
    pairs += list(itertools.combinations(others, 2))
    return pairs


def compare_methods_across_types(variability, pairs):
    """Paired comparison of two methods, with the cell type as the unit.

    For each cell type both methods have a standard deviation; the test asks
    whether the differences are centred on zero (Wilcoxon signed-rank).
    Rare and abundant cell types are tested separately.
    """
    rows = []
    for (scale, metric), table in variability.groupby(["scale", "metric"], sort=True):
        for statistic in STATISTICS:
            wide = table.pivot(index="cell_type", columns="method", values=statistic)
            rare = table.drop_duplicates("cell_type").set_index("cell_type")["rare"]
            for subset, is_rare in (("rare", True), ("abundant", False)):
                types = rare.index[rare == is_rare]
                for method_a, method_b in pairs:
                    if method_a not in wide or method_b not in wide:
                        continue
                    both = wide.loc[wide.index.isin(types), [method_a, method_b]].dropna()
                    difference = (both[method_a] - both[method_b]).to_numpy()
                    p_value, nonzero = paired_wilcoxon(difference)
                    rows.append({
                        "scale": scale, "metric": metric, "statistic": statistic, "cell_types": subset,
                        "method_a": method_a, "method_b": method_b,
                        "n_cell_types": int(both.shape[0]),
                        "median_a": float(both[method_a].median()) if len(both) else np.nan,
                        "median_b": float(both[method_b].median()) if len(both) else np.nan,
                        "median_difference": float(np.median(difference)) if len(both) else np.nan,
                        "n_a_larger": int((difference > 0).sum()),
                        "n_b_larger": int((difference < 0).sum()),
                        "p_value": p_value,
                    })
    result = pd.DataFrame(rows)
    if len(result):
        # Correct for the number of method pairs within each family of tests.
        family = ["scale", "metric", "statistic", "cell_types"]
        result["p_holm"] = result.groupby(family)["p_value"].transform(lambda p: holm(p.to_numpy()))
    return result


def seed_sd_by_replicate(clean):
    """Spread between seeds within each single replicate dataset.

    One row per (scale, metric, method, replicate, cell type): the standard
    deviation of the score across the seeds run on that dataset.
    """
    rows = []
    keys = ["metric", "method", "replicate", "cell_type"]
    for (metric, method, replicate, cell_type), group in clean.groupby(keys, sort=True):
        if len(group) < 2:
            continue
        for scale in SCALES:
            rows.append({
                "scale": scale, "metric": metric, "method": method, "replicate": replicate,
                "cell_type": cell_type, "rare": bool(group["rare"].iloc[0]),
                "n_seeds": len(group),
                "sd_seed": float(np.std(to_scale(group["value"], scale), ddof=1)),
            })
    return pd.DataFrame(rows)


def compare_methods_across_replicates(seed_sd, pairs):
    """Paired comparison of two methods, with the replicate dataset as the unit.

    Within each replicate, the seed-to-seed spread is averaged over the rare
    (or abundant) cell types; the test then pairs the two methods by replicate.
    """
    rows = []
    for (scale, metric), table in seed_sd.groupby(["scale", "metric"], sort=True):
        for subset, is_rare in (("rare", True), ("abundant", False)):
            part = table[table["rare"] == is_rare]
            wide = part.pivot_table(index="replicate", columns="method", values="sd_seed", aggfunc="mean")
            for method_a, method_b in pairs:
                if method_a not in wide or method_b not in wide:
                    continue
                both = wide[[method_a, method_b]].dropna()
                difference = (both[method_a] - both[method_b]).to_numpy()
                p_value, _ = paired_wilcoxon(difference)
                rows.append({
                    "scale": scale, "metric": metric, "statistic": "sd_seed", "cell_types": subset,
                    "method_a": method_a, "method_b": method_b,
                    "n_replicates": int(both.shape[0]),
                    "mean_a": float(both[method_a].mean()) if len(both) else np.nan,
                    "mean_b": float(both[method_b].mean()) if len(both) else np.nan,
                    "median_difference": float(np.median(difference)) if len(both) else np.nan,
                    "p_value": p_value,
                })
    result = pd.DataFrame(rows)
    if len(result):
        family = ["scale", "metric", "cell_types"]
        result["p_holm"] = result.groupby(family)["p_value"].transform(lambda p: holm(p.to_numpy()))
    return result


def bootstrap_differences(clean, pairs, n_bootstrap, seed, scale="raw"):
    """Confidence intervals for the difference in variability between two methods.

    The quantity is the median, over rare cell types, of
    (standard deviation under method A - standard deviation under method B).
    Uncertainty comes from having only a handful of replicate datasets, so
    whole replicates are resampled with replacement (a cluster bootstrap),
    keeping all seeds and all methods of a replicate together.
    With fewer than about 8 replicates these intervals are rough.
    """
    rng = np.random.default_rng(seed)
    rare = clean[clean["rare"]]
    replicates = sorted(rare["replicate"].unique())
    methods = sorted({m for pair in pairs for m in pair})
    statistics = ["sd_seed", "sd_total"]
    rows = []

    for metric, table in rare.groupby("metric", sort=True):
        cell_types = sorted(table["cell_type"].unique())
        # values[(method, cell type)][replicate] = scores of the runs on that replicate
        values = {}
        for (method, cell_type, replicate), group in table.groupby(["method", "cell_type", "replicate"]):
            values.setdefault((method, cell_type), {})[replicate] = to_scale(group["value"], scale)

        def summary(sample):
            """statistic -> method -> array over cell types, for one sample of replicates."""
            result = {s: {m: np.full(len(cell_types), np.nan) for m in methods} for s in statistics}
            for method in methods:
                for i, cell_type in enumerate(cell_types):
                    available = values.get((method, cell_type), {})
                    pieces, groups = [], []
                    for position, replicate in enumerate(sample):
                        if replicate in available:
                            pieces.append(available[replicate])
                            # A replicate drawn twice counts as two separate groups.
                            groups.append(np.full(available[replicate].size, position))
                    if len(pieces) < 2:
                        continue
                    parts = variance_components(np.concatenate(pieces), np.concatenate(groups))
                    for s in statistics:
                        result[s][method][i] = parts[s]
            return result

        observed = summary(replicates)
        draws = {(s, pair): [] for s in statistics for pair in pairs}
        for _ in range(n_bootstrap):
            sample = rng.choice(replicates, size=len(replicates), replace=True)
            resampled = summary(sample)
            for s in statistics:
                for a, b in pairs:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        draws[(s, (a, b))].append(np.nanmedian(resampled[s][a] - resampled[s][b]))

        for s in statistics:
            for a, b in pairs:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    estimate = np.nanmedian(observed[s][a] - observed[s][b])
                    low, high = np.nanpercentile(draws[(s, (a, b))], [2.5, 97.5])
                rows.append({
                    "scale": scale, "metric": metric, "statistic": s, "method_a": a, "method_b": b,
                    "median_difference": float(estimate), "ci_low": float(low), "ci_high": float(high),
                    "n_replicates": len(replicates), "n_bootstrap": n_bootstrap,
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Hypothesis 2: are rare cell types less stable than abundant ones?
# --------------------------------------------------------------------------
def rare_vs_abundant(variability, min_types=3):
    """Within each method, relate variability to how abundant a cell type is.

    Two views of the same question:
      * Spearman correlation between abundance (cells per dataset) and the
        standard deviation, across all cell types. Negative = rarer types vary more.
      * Mann-Whitney U test comparing the rare group with the abundant group.
    """
    rows = []
    for (scale, metric, method), table in variability.groupby(["scale", "metric", "method"], sort=True):
        for statistic in STATISTICS:
            part = table[["mean_cells", "rare", statistic]].dropna()
            rare = part.loc[part["rare"], statistic].to_numpy()
            abundant = part.loc[~part["rare"], statistic].to_numpy()
            row = {
                "scale": scale, "metric": metric, "method": method, "statistic": statistic,
                "n_rare": rare.size, "n_abundant": abundant.size,
                "median_rare": float(np.median(rare)) if rare.size else np.nan,
                "median_abundant": float(np.median(abundant)) if abundant.size else np.nan,
                "spearman_rho": np.nan, "spearman_p": np.nan, "mann_whitney_p": np.nan,
            }
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if len(part) >= 2 * min_types and part[statistic].nunique() > 1:
                    rho, p_value = scipy_stats.spearmanr(np.log10(part["mean_cells"]), part[statistic])
                    row["spearman_rho"], row["spearman_p"] = float(rho), float(p_value)
                if rare.size >= min_types and abundant.size >= min_types:
                    row["mann_whitney_p"] = float(
                        scipy_stats.mannwhitneyu(rare, abundant, alternative="two-sided").pvalue)
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Label-free check: do a cell's neighbours stay the same between seeds?
# --------------------------------------------------------------------------
def overlap_summary(overlap, cell_types, cfg, min_types=3):
    """Mean neighbour overlap between seeds, per method and cell type, plus rare-vs-abundant tests."""
    rarity = cfg["rarity"]
    table = overlap[(overlap["n_cells"] >= rarity["min_cells"]) & overlap["value"].notna()].copy()
    info = cell_types.set_index("cell_type")
    table["rare"] = table["cell_type"].map(info["rare"]).astype(bool)

    by_type = (table.groupby(["method", "cell_type", "rare"], as_index=False)
               .agg(mean_overlap=("value", "mean"), sd_overlap=("value", "std"),
                    n_pairs=("value", "size"), mean_cells=("n_cells", "mean")))

    rows = []
    for method, part in by_type.groupby("method", sort=True):
        rare = part.loc[part["rare"], "mean_overlap"].to_numpy()
        abundant = part.loc[~part["rare"], "mean_overlap"].to_numpy()
        row = {
            "method": method, "n_rare": rare.size, "n_abundant": abundant.size,
            "median_overlap_rare": float(np.median(rare)) if rare.size else np.nan,
            "median_overlap_abundant": float(np.median(abundant)) if abundant.size else np.nan,
            "spearman_rho": np.nan, "spearman_p": np.nan, "mann_whitney_p": np.nan,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if len(part) >= 2 * min_types and part["mean_overlap"].nunique() > 1:
                rho, p_value = scipy_stats.spearmanr(np.log10(part["mean_cells"]), part["mean_overlap"])
                row["spearman_rho"], row["spearman_p"] = float(rho), float(p_value)
            if rare.size >= min_types and abundant.size >= min_types:
                row["mann_whitney_p"] = float(
                    scipy_stats.mannwhitneyu(rare, abundant, alternative="two-sided").pvalue)
        rows.append(row)
    return by_type, pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Supplementary: Brown-Forsythe (median-centred Levene) tests per cell type
# --------------------------------------------------------------------------
def brown_forsythe(clean, methods, scale="raw"):
    """Brown-Forsythe test of equal spread across methods, one cell type at a time.

    Runs on the same dataset are not independent, so the test is applied at
    two levels where the observations are (close to) independent:

      seed level       each run minus the mean of its (method, replicate):
                       compares seed-to-seed spread
      replicate level  the mean of each (method, replicate):
                       compares spread between datasets

    Because every method sees the same replicates, the methods' values are
    positively related, which makes this test conservative (it finds too
    little rather than too much). It is a familiar cross-check, not the main
    analysis.
    """
    rows = []
    table = clean[clean["method"].isin(methods)].copy()
    table["value"] = to_scale(table["value"], scale)
    for (metric, cell_type), group in table.groupby(["metric", "cell_type"], sort=True):
        cell_mean = group.groupby(["method", "replicate"])["value"].transform("mean")
        cell_size = group.groupby(["method", "replicate"])["value"].transform("size")
        residual = (group["value"] - cell_mean)[cell_size >= 2]
        seed_groups = [residual[group.loc[residual.index, "method"] == m].to_numpy() for m in methods]
        replicate_means = group.groupby(["method", "replicate"])["value"].mean()
        replicate_groups = [replicate_means[m].to_numpy() if m in replicate_means.index.get_level_values(0)
                            else np.array([]) for m in methods]
        for level, groups in (("seed", seed_groups), ("replicate", replicate_groups)):
            p_value = statistic = np.nan
            if all(g.size >= 2 for g in groups) and len(groups) >= 2:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    statistic, p_value = scipy_stats.levene(*groups, center="median")
            rows.append({
                "scale": scale, "metric": metric, "cell_type": cell_type,
                "rare": bool(group["rare"].iloc[0]), "level": level,
                "methods": " vs ".join(methods),
                "statistic": float(statistic), "p_value": float(p_value),
            })
    result = pd.DataFrame(rows)
    if len(result):
        result["p_holm"] = result.groupby(["metric", "level"])["p_value"].transform(lambda p: holm(p.to_numpy()))
    return result


# --------------------------------------------------------------------------
# Titration experiment
# --------------------------------------------------------------------------
def titration_table(titration_clean, main_clean):
    """Variability of the target cell type at each level of artificial rarity.

    The untouched replicates of the main experiment are added as the top
    level, labelled with the type's real number of cells.
    """
    rows = []
    targets = [t for t in titration_clean["target_type"].unique() if t]
    for target in targets:
        part = titration_clean[(titration_clean["target_type"] == target)
                               & (titration_clean["cell_type"] == target)]
        used_replicates = part["replicate"].unique()
        full = main_clean[(main_clean["cell_type"] == target) & main_clean["replicate"].isin(used_replicates)]
        pieces = [(level, group, False) for level, group in part.groupby("level")]
        if len(full):
            pieces.append((int(round(full["n_cells"].mean())), full, True))
        for level, group, untouched in pieces:
            for (metric, method), runs in group.groupby(["metric", "method"], sort=True):
                for scale in SCALES:
                    parts = variance_components(to_scale(runs["value"], scale), runs["replicate"])
                    rows.append({"target_type": target, "cells_kept": int(level), "untouched": untouched,
                                 "scale": scale, "metric": metric, "method": method, **parts})
    return pd.DataFrame(rows)
