"""Thesis figures, drawn from the tables written by analyze.py.

Main design
    fig1_seed_sd_vs_abundance   seed SD of every cell type against its size, one panel per method
    fig2_variance_split         how much of the run-to-run spread is seed vs dataset, rare vs abundant
    fig3_method_pairs           seed SD of each cell type under WNN vs each other method
    fig4_bootstrap              method differences for rare types, with cluster-bootstrap 95% intervals
    fig5_overlap_vs_abundance   label-free check: neighbour overlap between seeds against size
    figS1_mean_scores           mean score of every cell type and method (context for the SDs)

Titration design
    fig6_rarity_titration       seed SD of the target type as it is made rarer

Each figure is saved in every format listed in figures.formats. Rare cell
types are always drawn as filled markers and abundant ones as hollow markers,
so the distinction never relies on colour alone.
"""

import os

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analyze import HEADLINE_METRIC  # noqa: E402
from .config import paths  # noqa: E402
from .methods import display_name  # noqa: E402

# One fixed colour per method, so a method has the same colour in every
# figure no matter which methods are shown. The first three are a
# colour-blind-checked categorical set; the controls are greys.
METHOD_COLORS = {
    "wnn": "#257de0",
    "totalvi": "#f47230",
    "scmodal": "#00b894",
    "pca_concat": "#8a8a8a",
    "noise_control": "#4d4d4d",
}
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"

METRIC_LABELS = {
    "purity": "Neighbour purity",
    "purity_matched": "Neighbour purity (size-matched)",
    "knn_f1": "kNN-vote F1",
    "cluster_f1": "Best-cluster F1",
}


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": TEXT_MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT_MUTED, "ytick.color": TEXT_MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 100, "savefig.bbox": "tight",
    })


def color(method):
    return METHOD_COLORS.get(method, TEXT_MUTED)


def metric_label(metric):
    return METRIC_LABELS.get(metric, metric)


def ordered_methods(cfg, available):
    """Methods to draw: the ones listed in figures.methods first, in that order, if they have data."""
    wanted = [m for m in cfg["figures"]["methods"] if m in available]
    return wanted or sorted(available)


def save(fig, cfg, name):
    folder = paths(cfg)["figures"]
    os.makedirs(folder, exist_ok=True)
    written = []
    for fmt in cfg["figures"]["formats"]:
        path = os.path.join(folder, f"{name}.{fmt}")
        fig.savefig(path, dpi=cfg["figures"]["dpi"])
        written.append(os.path.basename(path))
    plt.close(fig)
    print(f"  {', '.join(written)}")


def rare_legend(ax, method="wnn"):
    """Legend entries for filled (rare) vs hollow (abundant) markers."""
    ax.scatter([], [], s=28, color=TEXT_MUTED, label="rare type")
    ax.scatter([], [], s=28, facecolors="none", edgecolors=TEXT_MUTED, linewidths=1.2, label="abundant type")


def _dots(ax, x, y, rare, method, size=28):
    c = color(method)
    rare = np.asarray(rare, dtype=bool)
    ax.scatter(np.asarray(x)[~rare], np.asarray(y)[~rare], s=size, facecolors="none", edgecolors=c,
               linewidths=1.2, zorder=3)
    ax.scatter(np.asarray(x)[rare], np.asarray(y)[rare], s=size, color=c, edgecolors="white",
               linewidths=0.8, zorder=4)


def _rare_cutoff_line(ax, variability, cfg):
    """Vertical dashed line at the rarity cut-off, in cells per dataset."""
    rare = variability[variability["rare"]]
    abundant = variability[~variability["rare"]]
    if len(rare) and len(abundant):
        cut = np.sqrt(rare["mean_cells"].max() * abundant["mean_cells"].min())
        ax.axvline(cut, color=TEXT_MUTED, linestyle="--", linewidth=0.8, zorder=1)


# --------------------------------------------------------------------------
# Main design
# --------------------------------------------------------------------------
def fig_seed_sd_vs_abundance(variability, cfg, metric=HEADLINE_METRIC, scale="raw", statistic="sd_seed"):
    table = variability[(variability["metric"] == metric) & (variability["scale"] == scale)].dropna(
        subset=[statistic])
    methods = ordered_methods(cfg, set(table["method"]))
    if table.empty or not methods:
        return None
    fig, axes = plt.subplots(1, len(methods), figsize=(2.6 * len(methods) + 0.4, 2.8),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, method in zip(axes[0], methods):
        part = table[table["method"] == method]
        _dots(ax, part["mean_cells"], part[statistic], part["rare"], method)
        ax.set_xscale("log")
        ax.set_title(display_name(method))
        ax.set_xlabel("Cells of the type per dataset")
        _rare_cutoff_line(ax, table, cfg)
    axes[0][0].set_ylabel(f"{'Seed' if statistic == 'sd_seed' else 'Total'} SD of score")
    rare_legend(axes[0][-1])
    axes[0][-1].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Run-to-run spread by cell type size: {metric_label(metric)}", x=0.01, ha="left")
    return fig


def fig_variance_split(variability, cfg, metric=HEADLINE_METRIC, scale="raw"):
    """Stacked bars: median seed variance and replicate variance, rare vs abundant, per method."""
    table = variability[(variability["metric"] == metric) & (variability["scale"] == scale)].dropna(
        subset=["sd_seed", "sd_replicate"])
    methods = ordered_methods(cfg, set(table["method"]))
    if table.empty or not methods:
        return None
    groups = [("rare", True), ("abundant", False)]
    fig, ax = plt.subplots(figsize=(1.5 * len(methods) + 1.6, 3.0))
    width = 0.36
    positions = np.arange(len(methods))
    for offset, (label, is_rare) in zip((-width / 2 - 0.01, width / 2 + 0.01), groups):
        seed_var, rep_var = [], []
        for method in methods:
            part = table[(table["method"] == method) & (table["rare"] == is_rare)]
            seed_var.append(float((part["sd_seed"] ** 2).median()) if len(part) else 0.0)
            rep_var.append(float((part["sd_replicate"] ** 2).median()) if len(part) else 0.0)
        colours = [color(m) for m in methods]
        x = positions + offset
        ax.bar(x, seed_var, width, color=colours, edgecolor="white", linewidth=1.5,
               hatch=None if is_rare else "////", alpha=1.0 if is_rare else 0.55)
        ax.bar(x, rep_var, width, bottom=seed_var, color="#d9d9d9", edgecolor="white", linewidth=1.5,
               hatch=None if is_rare else "////")
        for xi in x:
            ax.text(xi, 0, label[0].upper(), ha="center", va="top", fontsize=7, color=TEXT_MUTED,
                    transform=ax.get_xaxis_transform())
    ax.set_xticks(positions, [display_name(m) for m in methods])
    ax.tick_params(axis="x", pad=11)
    ax.set_ylabel("Variance of score (median over types)")
    ax.set_title(f"Seed vs dataset variance: {metric_label(metric)}", loc="left")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=TEXT_MUTED, label="coloured part = seed (method randomness)"),
        plt.Rectangle((0, 0), 1, 1, color="#d9d9d9", label="grey part = dataset (beyond seed)"),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=TEXT_MUTED, hatch="////",
                      label="hatched = abundant types"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.text(0.0, -0.2, "R = rare types, A = abundant types", transform=ax.transAxes, fontsize=7,
            color=TEXT_MUTED)
    return fig


def fig_method_pairs(variability, cfg, metric=HEADLINE_METRIC, scale="raw", statistic="sd_seed"):
    """One panel per compared method: SD under the reference (x) vs under that method (y)."""
    reference = cfg["stats"]["reference_method"]
    table = variability[(variability["metric"] == metric) & (variability["scale"] == scale)]
    wide = table.pivot(index="cell_type", columns="method", values=statistic)
    rare = table.drop_duplicates("cell_type").set_index("cell_type")["rare"]
    others = [m for m in cfg["stats"]["compare_methods"] if m in wide and m != reference]
    if reference not in wide or not others:
        return None
    fig, axes = plt.subplots(1, len(others), figsize=(2.9 * len(others) + 0.4, 3.1), squeeze=False,
                             layout="constrained")
    top = float(np.nanmax(wide[[reference, *others]].to_numpy())) * 1.08 or 1.0
    for ax, method in zip(axes[0], others):
        both = wide[[reference, method]].dropna()
        _dots(ax, both[reference], both[method], rare.reindex(both.index).to_numpy(), method)
        ax.plot([0, top], [0, top], color=TEXT_MUTED, linewidth=0.8, linestyle="--", zorder=1)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Seed SD under {display_name(reference)}")
        ax.set_ylabel(f"Seed SD under {display_name(method)}")
        above = int((both[method] > both[reference]).sum())
        ax.set_title(f"{display_name(method)}: higher in {above} of {len(both)} types", fontsize=9)
    rare_legend(axes[0][-1])
    axes[0][-1].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Each dot is a cell type. Above the line = less stable than {display_name(reference)}",
                 x=0.01, ha="left", fontsize=9)
    return fig


def fig_bootstrap(bootstrap, cfg, scale="raw", statistic="sd_seed"):
    """Forest plot: median difference in seed SD over rare types, with 95% intervals, per metric."""
    table = bootstrap[(bootstrap["scale"] == scale) & (bootstrap["statistic"] == statistic)].dropna(
        subset=["median_difference"])
    if table.empty:
        return None
    table = table.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(table) + 1.0))
    labels = []
    for i, row in enumerate(table.itertuples()):
        y = len(table) - 1 - i
        c = color(row.method_a)
        ax.plot([row.ci_low, row.ci_high], [y, y], color=c, linewidth=2, solid_capstyle="round")
        ax.scatter([row.median_difference], [y], s=36, color=c, edgecolors="white", linewidths=1, zorder=3)
        labels.append(f"{display_name(row.method_a)} - {display_name(row.method_b)}, {metric_label(row.metric)}")
    ax.axvline(0, color=TEXT_MUTED, linewidth=0.8)
    ax.set_yticks(range(len(table) - 1, -1, -1), labels, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in seed SD, rare types (median, 95% cluster-bootstrap interval)")
    n_reps = int(table["n_replicates"].iloc[0])
    ax.set_title(f"Right of 0 = first method less stable ({n_reps} replicate datasets resampled)",
                 loc="left", fontsize=9)
    return fig


def fig_overlap_vs_abundance(overlap_by_type, cfg):
    methods = ordered_methods(cfg, set(overlap_by_type["method"]))
    if overlap_by_type.empty or not methods:
        return None
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for method in methods:
        part = overlap_by_type[overlap_by_type["method"] == method].sort_values("mean_cells")
        _dots(ax, part["mean_cells"], part["mean_overlap"], part["rare"], method, size=22)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Cells of the type per dataset")
    ax.set_ylabel("Neighbour overlap between seeds (Jaccard)")
    ax.set_title("Do a cell's neighbours stay the same between seeds?", loc="left")
    handles = [plt.Line2D([], [], color=color(m), marker="o", linestyle="", label=display_name(m)) for m in methods]
    handles += [plt.Line2D([], [], color=TEXT_MUTED, marker="o", linestyle="", label="rare type (filled)"),
                plt.Line2D([], [], color=TEXT_MUTED, marker="o", markerfacecolor="none", linestyle="",
                           label="abundant type (hollow)")]
    ax.legend(handles=handles, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    return fig


def fig_mean_scores(variability, cfg, metric=HEADLINE_METRIC, scale="raw"):
    """Heatmap of the mean score, cell types (rarest at the top) x methods."""
    table = variability[(variability["metric"] == metric) & (variability["scale"] == scale)]
    methods = ordered_methods(cfg, set(table["method"]))
    if table.empty or not methods:
        return None
    order = table.drop_duplicates("cell_type").sort_values("mean_cells")
    wide = table.pivot(index="cell_type", columns="method", values="mean").reindex(order["cell_type"])[methods]
    fig, ax = plt.subplots(figsize=(0.9 * len(methods) + 2.6, 0.24 * len(wide) + 1.2))
    image = ax.imshow(wide.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1)
    labels = [f"{name}{' *' if is_rare else ''}" for name, is_rare in zip(order["cell_type"], order["rare"])]
    ax.set_yticks(range(len(wide)), labels, fontsize=7)
    ax.set_xticks(range(len(methods)), [display_name(m) for m in methods], fontsize=8)
    ax.grid(False)
    for i in range(wide.shape[0]):
        for j in range(wide.shape[1]):
            value = wide.iat[i, j]
            if not np.isnan(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if value > 0.6 else TEXT)
    fig.colorbar(image, ax=ax, fraction=0.05, pad=0.02, label="Mean score over runs")
    ax.set_title(f"{metric_label(metric)} (* = rare; rarest at top)", loc="left", fontsize=9)
    return fig


# --------------------------------------------------------------------------
# Titration design
# --------------------------------------------------------------------------
def fig_titration(titration, cfg, metric=HEADLINE_METRIC, scale="raw"):
    table = titration[(titration["metric"] == metric) & (titration["scale"] == scale)].dropna(subset=["sd_seed"])
    targets = sorted(table["target_type"].unique())
    if table.empty or not targets:
        return None
    methods = ordered_methods(cfg, set(table["method"]))
    fig, axes = plt.subplots(1, len(targets), figsize=(3.4 * len(targets) + 1.2, 2.9), squeeze=False, sharey=True,
                             layout="constrained")
    for ax, target in zip(axes[0], targets):
        part = table[table["target_type"] == target]
        for method in methods:
            rows = part[part["method"] == method].sort_values("cells_kept")
            if rows.empty:
                continue
            ax.plot(rows["cells_kept"], rows["sd_seed"], color=color(method), linewidth=2, marker="o",
                    markersize=5, markeredgecolor="white", label=display_name(method))
            untouched = rows[rows["untouched"].astype(bool)]
            if len(untouched):
                ax.scatter(untouched["cells_kept"], untouched["sd_seed"], s=70, facecolors="none",
                           edgecolors=color(method), linewidths=1.2, zorder=4)
        ax.set_xscale("log")
        levels = sorted(part["cells_kept"].unique())
        ax.set_xticks(levels, [str(int(v)) for v in levels])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(target)
        ax.set_xlabel("Cells of the target type kept")
    axes[0][0].set_ylabel("Seed SD of the target type's score")
    axes[0][-1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"Making a type rare on purpose: {metric_label(metric)} (ringed = untouched data)",
                 x=0.01, ha="left", fontsize=9)
    return fig


# --------------------------------------------------------------------------
def _load(cfg, name, design_name):
    path = os.path.join(paths(cfg)["tables"], f"{name}_{design_name}.csv")
    if not os.path.exists(path):
        return None
    table = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for column in ("rare", "untouched"):
        if column in table:
            table[column] = table[column].astype(str).str.lower().isin(["true", "1"])
    return table


def make_figures(cfg, design_name="main", results=None):
    """Draw every figure that the available tables allow.

    ``results`` is the dictionary returned by analyze(); without it the
    tables are read from disk, so figures can be redrawn without redoing the
    statistics:  python -c "from stability.config import load_config;
    from stability.figures import make_figures; make_figures(load_config('config.yaml'))"
    """
    style()
    results = results or {}

    def table(name):
        value = results.get(name)
        return value if value is not None else _load(cfg, name, design_name)

    print("Drawing figures:")
    suffix = "" if design_name == "main" else f"_{design_name}"
    drawn = []
    if design_name == "titration":
        titration = table("titration")
        if titration is not None and len(titration):
            drawn.append(("fig6_rarity", fig_titration(titration, cfg)))
    else:
        variability = table("variability")
        if variability is not None and len(variability):
            drawn.append(("fig1_seed_sd_vs_abundance", fig_seed_sd_vs_abundance(variability, cfg)))
            drawn.append(("fig2_variance_split", fig_variance_split(variability, cfg)))
            drawn.append(("fig3_method_pairs", fig_method_pairs(variability, cfg)))
            drawn.append(("figS1_mean_scores", fig_mean_scores(variability, cfg)))
            # The same main figure for every other metric, as supplementary figures.
            for metric in sorted(set(variability["metric"]) - {HEADLINE_METRIC}):
                drawn.append((f"figS2_seed_sd_vs_abundance_{metric}",
                              fig_seed_sd_vs_abundance(variability, cfg, metric=metric)))
            drawn.append(("figS3_seed_sd_vs_abundance_arcsine",
                          fig_seed_sd_vs_abundance(variability, cfg, scale="arcsine")))
        bootstrap = table("bootstrap")
        if bootstrap is not None and len(bootstrap):
            drawn.append(("fig4_bootstrap", fig_bootstrap(bootstrap, cfg)))
    overlap = table("overlap_by_type")
    if overlap is not None and len(overlap):
        drawn.append(("fig5_overlap_vs_abundance", fig_overlap_vs_abundance(overlap, cfg)))

    for name, fig in drawn:
        if fig is None:
            print(f"  {name}: skipped (not enough data)")
            continue
        save(fig, cfg, f"{name}{suffix}")
