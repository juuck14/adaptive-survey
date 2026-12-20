"""Visualize four-method parameter recovery and attainment of the Fixed target."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


BUDGETS = tuple(range(3, 10))
REPLICATES = tuple(range(1, 11))
PANEL_DRAWS = 8192
PANEL_SCRAMBLE_SEED = 20261203
PANEL_DRAW_NOTE = f"Panel MMNL uses {PANEL_DRAWS:,} Sobol-based draws (scramble seed {PANEL_SCRAMBLE_SEED})."
ENDPOINTS = (
    ("mnl_mean", "MNL means", "mnl", "mean"),
    ("panel_mean", "Panel MMNL means", "panel_mmnl", "mean"),
    ("panel_sd", "Panel MMNL random SDs", "panel_mmnl", "random_sd"),
    ("panel_joint", "Panel MMNL joint", None, None),
)
INK = "#172C43"
MUTED = "#4D6375"
FIXED = "#59636D"
UNREACHED = "#6C7684"
GRID = "#DCE6EB"
LIGHT_BLUE = "#F0F7F8"
METHODS = {
    "fixed": ("Fixed efficient design", FIXED, "--", "o"),
    "bayesian": ("Bayesian", "#00767D", "-", "s"),
    "non_graph": ("Non-graph", "#794D93", "-.", "^"),
    "graph": ("Graph-based", "#A9561A", ":", "D"),
}
ADAPTIVE = tuple(method for method in METHODS if method != "fixed")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_figure(fig, folder, stem):
    fig.savefig(folder / f"{stem}.png", dpi=240)
    fig.savefig(folder / f"{stem}.pdf")
    plt.close(fig)


def plot_curves(source, output):
    data = {}
    for row in read_rows(source / "budget_curves.csv"):
        key = (row["generator"], row["family"], row["method"], int(row["budget"]))
        if row["generator"] == "panel_mmnl" and int(row["sobol_draws"]) != PANEL_DRAWS:
            raise ValueError(f"Incorrect draw count for {key}")
        rmse = float(row["pooled_rmse"])
        if key in data or not np.isfinite(rmse) or rmse < 0:
            raise ValueError(f"Invalid or duplicate RMSE for {key}")
        data[key] = rmse

    fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.8), sharey=True)
    fig.subplots_adjust(left=.104, right=.972, bottom=.217, top=.675, wspace=.18)
    fig.text(.055, .925, "Parameter recovery at equal question budgets",
             fontsize=21, fontweight="bold", color=INK)
    fig.text(.055, .865, "10 paired simulations · 1,500 respondents per simulation",
             fontsize=11, color=MUTED)
    fig.text(.537, .087, "Questions per respondent", ha="center", fontsize=12, color=INK)
    fig.text(.036, .446, "Pooled RMSE", rotation=90, ha="center", va="center",
             fontsize=12, color=INK)

    legends = []
    values = []
    n_common = 0
    for axis, (_, title, generator, family) in zip(axes, ENDPOINTS[:3], strict=True):
        axis.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=12.5, pad=15)
        axis.set_xlim(2.72, 9.27)
        axis.set_xticks(BUDGETS)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, linewidth=.85)
        axis.tick_params(axis="both", length=0, pad=8)
        axis.spines[["top", "left", "right"]].set_visible(False)
        axis.spines["bottom"].set_color(GRID)

        baseline = [data[generator, family, method, BUDGETS[0]] for method in METHODS]
        common_start = max(baseline) - min(baseline) < 1e-12
        n_common += common_start
        legends = []
        for method, (label, color, style, marker) in METHODS.items():
            rmse = [data[generator, family, method, k] for k in BUDGETS]
            values.extend(rmse)
            line, = axis.plot(
                BUDGETS, rmse, label=label, color=color, linestyle=style, marker=marker,
                markerfacecolor="white" if method == "fixed" else color,
                markeredgewidth=1.3, markersize=5.5, linewidth=2.0,
                markevery=(1, 1) if common_start else None,
            )
            legends.append(line)
        if common_start:
            axis.scatter([BUDGETS[0]], [baseline[0]], marker="o", s=38,
                         color="white", edgecolor=FIXED, linewidth=1.3, zorder=5)

    margin = max(.07 * (max(values) - min(values)), .003)
    axes[0].set_ylim(max(0, min(values) - margin), max(values) + margin)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    fig.legend(handles=legends, loc="upper left", bbox_to_anchor=(.048, .831), frameon=False,
               ncols=4, fontsize=10.5, columnspacing=1.65, handlelength=2.45, handletextpad=.55)
    shared_start_note = "All methods share the first three questions and responses. " if n_common == len(axes) else ""
    fig.text(.055, .031, shared_start_note + PANEL_DRAW_NOTE, fontsize=9.2, color=MUTED)
    save_figure(fig, output, "figure_equal_budget")


def minimum_budget(row):
    value = row["minimum_budget"].strip()
    if not value:
        return None
    budget = int(value)
    if budget not in BUDGETS:
        raise ValueError(f"Budget outside 3–9: {budget}")
    return budget


def load_crossings(source):
    pooled = {}
    for row in read_rows(source / "minimum_pooled.csv"):
        key = (row["endpoint"], row["method"])
        if key in pooled:
            raise ValueError(f"Duplicate pooled result for {key}")
        pooled[key] = (minimum_budget(row), int(row["n_reached"]), int(row["n_rounds"]))

    runs = defaultdict(dict)
    for row in read_rows(source / "minimum_per_run.csv"):
        key = (row["endpoint"], row["method"])
        replicate = int(row["replicate"])
        if replicate in runs[key]:
            raise ValueError(f"Duplicate replicate {replicate} for {key}")
        runs[key][replicate] = minimum_budget(row)
    return pooled, runs


def scatter_replicates(axis, x, center_y, count, color):
    columns = min(count, 3)
    widths = [min(columns, count - start) for start in range(0, count, columns)]
    for level, width in enumerate(widths):
        xs = x + (np.arange(width) - (width - 1) / 2) * .146
        y = center_y + (level - (len(widths) - 1) / 2) * .112
        axis.scatter(xs, np.full(width, y), s=12, color=color, linewidths=0, zorder=3)


def plot_minimum(source, output):
    pooled, runs = load_crossings(source)
    fig, axes = plt.subplots(2, 2, figsize=(12.3, 7.55))
    fig.subplots_adjust(left=.127, right=.975, bottom=.149, top=.77, wspace=.40, hspace=.57)
    fig.text(.055, .943, "Adaptive budgets at the Fixed 9-question target",
             fontsize=21, fontweight="bold", color=INK)
    fig.text(.055, .903, "First budget with RMSE at or below the Fixed 9-question RMSE",
             fontsize=11, color=MUTED)
    fig.text(.545, .066, "Questions per respondent", ha="center", fontsize=11.5, color=INK)
    fig.text(.055, .025, "Panel MMNL joint requires both thresholds at the same budget. " + PANEL_DRAW_NOTE,
             fontsize=9.2, color=MUTED)

    miss_x, count_x = 10.38, 11.92
    for axis, (endpoint, title, _, _) in zip(axes.flat, ENDPOINTS, strict=True):
        axis.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=12.3, pad=11)
        axis.set_xlim(2.64, 12.46)
        axis.set_ylim(-.5, 2.5)
        axis.axvspan(9.53, 11.18, facecolor="#F3F5F7", zorder=0)
        axis.set_xticks([*BUDGETS, miss_x], labels=[*map(str, BUDGETS), "Not reached"])
        axis.set_yticks(range(2, -1, -1), labels=[METHODS[method][0] for method in ADAPTIVE])
        axis.tick_params(axis="x", length=0, pad=6, labelsize=8.7)
        axis.tick_params(axis="y", length=0, pad=9, labelsize=9.1)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color=GRID, linewidth=.7)
        axis.vlines(9, ymin=-.5, ymax=2.5, linewidth=.9, linestyles=(0, (3, 3)),
                    color=FIXED, alpha=.65)
        axis.spines[:].set_visible(False)
        axis.text(count_x, 2.62, "Reached", ha="center", va="bottom", fontsize=8.2, color=MUTED)
        for label, method in zip(axis.get_yticklabels(), ADAPTIVE, strict=True):
            label.set_color(METHODS[method][1])
        for y, method in zip(range(2, -1, -1), ADAPTIVE, strict=True):
            key = (endpoint, method)
            method_runs = runs[key]
            if set(method_runs) != set(REPLICATES):
                raise ValueError(f"Expected ten paired runs for {key}")
            color = METHODS[method][1]
            if y in {2, 0}:
                axis.axhspan(y - .5, y + .5, xmax=.698, facecolor=LIGHT_BLUE, zorder=.2)
            axis.axhline(y - .5, linewidth=.65, color=GRID, zorder=1)
            hits = Counter(method_runs.values())
            for budget, count in hits.items():
                scatter_replicates(axis, miss_x if budget is None else budget, y - .18,
                                   count, UNREACHED if budget is None else color)
            threshold, n_reached, n_rounds = pooled[key]
            if (n_reached, n_rounds) != (len(method_runs) - hits[None], len(method_runs)):
                raise ValueError(f"Reached totals disagree with paired runs for {key}")
            axis.scatter([miss_x if threshold is None else threshold], [y + .19], s=53,
                         marker="D", color=UNREACHED if threshold is None else color,
                         edgecolors="white", linewidths=.75, zorder=4)
            axis.text(count_x, y, f"{n_reached}/{n_rounds}",
                      ha="center", va="center", fontsize=9.3, color=INK)

    markers = [
        Line2D([], [], marker="D", linestyle="none", markeredgecolor="white", color=INK,
               markersize=7.8, label="Pooled across runs"),
        Line2D([], [], marker="o", linestyle="none", color=INK, markersize=4.2,
               label="Individual run against its paired Fixed 9-question result"),
    ]
    fig.legend(handles=markers, loc="upper left", bbox_to_anchor=(.047, .873),
               frameon=False, ncols=2, fontsize=10.2, columnspacing=2.0, handletextpad=.4)
    save_figure(fig, output, "figure_fixed_9_target")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    folder = Path(__file__).resolve().parent
    parser.add_argument("--source", type=Path, default=folder)
    parser.add_argument("--destination", type=Path, default=folder)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "pdf.fonttype": 42, "figure.facecolor": "white",
        "axes.facecolor": "white", "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "font.size": 10,
    }):
        plot_curves(args.source, args.destination)
        plot_minimum(args.source, args.destination)


if __name__ == "__main__":
    main()
