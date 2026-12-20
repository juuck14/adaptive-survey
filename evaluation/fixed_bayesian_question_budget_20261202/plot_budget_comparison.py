"""Plot pooled recovery error and the budgets that reach the Fixed target."""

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


BUDGETS = list(range(3, 10))
ENDPOINTS = (
    ("mnl_mean", "MNL means", "mnl", "mean"),
    ("panel_mean", "Panel MMNL means", "panel_mmnl", "mean"),
    ("panel_sd", "Panel MMNL random SDs", "panel_mmnl", "random_sd"),
    ("panel_joint", "Panel MMNL joint", None, None),
)
INK = "#172C43"
MUTED = "#4D6375"
FIXED = "#59636D"
BAYESIAN = "#00767D"
GRID = "#DCE6EB"
LIGHT_BLUE = "#F0F7F8"
UNREACHED = "#6C7684"
METHOD_STYLES = {
    "fixed": {"color": FIXED, "linestyle": "--", "marker": "o", "markerfacecolor": "white"},
    "bayesian": {"color": BAYESIAN, "linestyle": "-", "marker": "s", "markerfacecolor": BAYESIAN},
}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, folder, filename):
    fig.savefig(folder / f"{filename}.png", dpi=240)
    fig.savefig(folder / f"{filename}.pdf")
    plt.close(fig)


def plot_curves(sources, destination):
    data = {}
    for row in rows(sources / "budget_curves.csv"):
        key = (row["generator"], row["family"], row["method"], int(row["budget"]))
        rmse = float(row["pooled_rmse"])
        if key in data or not np.isfinite(rmse) or rmse < 0:
            raise ValueError(f"Invalid or duplicate RMSE for {key}")
        data[key] = rmse

    fig, panels = plt.subplots(1, 3, figsize=(12.0, 4.6), sharey=True)
    fig.subplots_adjust(left=.105, right=.97, bottom=.22, top=.667, wspace=.19)
    fig.text(.055, .925, "Parameter recovery at equal question budgets",
             fontsize=21, fontweight="bold", color=INK)
    fig.text(.055, .862, "10 paired simulations · 1,500 respondents per simulation",
             fontsize=11, color=MUTED)

    lines = []
    values = []
    for axis, (_, title, generator, family) in zip(panels, ENDPOINTS[:3], strict=True):
        axis.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=12.5, pad=15)
        axis.set_xlim(2.72, 9.28)
        axis.set_xticks(BUDGETS)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, linewidth=.85)
        axis.tick_params(axis="both", length=0, pad=8)
        axis.spines[["top", "left", "right"]].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        panel_lines = []
        for method, style in METHOD_STYLES.items():
            curve = [data[generator, family, method, k] for k in BUDGETS]
            values.extend(curve)
            line, = axis.plot(BUDGETS, curve, **style, linewidth=2.1, markersize=5.9,
                              markeredgewidth=1.35, zorder=3 if method == "fixed" else 4)
            panel_lines.append(line)
        # Show the open Fixed marker around Bayesian at any exactly coincident starting point.
        if abs(data[generator, family, "fixed", 3] - data[generator, family, "bayesian", 3]) < 1e-12:
            axis.plot(3, data[generator, family, "fixed", 3], color=FIXED, marker="o",
                      markerfacecolor="none", markeredgewidth=1.2, markersize=9.5, zorder=5)
        lines = panel_lines

    span = max(values) - min(values)
    margin = max(.07 * span, .003)
    panels[0].set_ylim(max(0, min(values) - margin), max(values) + margin)
    panels[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    panels[0].yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    fig.text(.035, .444, "Pooled RMSE", rotation=90, ha="center", va="center",
             fontsize=12, color=INK)
    fig.text(.537, .082, "Questions per respondent", ha="center", fontsize=12, color=INK)
    fig.legend(lines, ["Fixed efficient design", "Bayesian adaptive (1,200 training respondents)"],
               loc="upper left", bbox_to_anchor=(.048, .828), frameon=False, ncols=2,
               fontsize=10.7, columnspacing=2.3, handlelength=2.8, handletextpad=.65)
    save(fig, destination, "figure_equal_budget")


def minimum_budget(row):
    value = row["minimum_budget"].strip()
    if not value:
        return None
    budget = int(value)
    if budget not in BUDGETS:
        raise ValueError(f"Budget outside 3–9: {budget}")
    return budget


def scatter_replicates(axis, x, center_y, count, color):
    columns = min(count, 3)
    occupancy = [min(columns, count - start) for start in range(0, count, columns)]
    for level, width in enumerate(occupancy):
        xs = x + (np.arange(width) - (width - 1) / 2) * .105
        y = center_y + (level - (len(occupancy) - 1) / 2) * .105
        axis.scatter(xs, np.full(width, y), s=16, color=color, linewidths=0, zorder=3)


def plot_minimum(sources, destination):
    pooled = {row["endpoint"]: minimum_budget(row) for row in rows(sources / "minimum_pooled.csv")}
    rounds = defaultdict(dict)
    for row in rows(sources / "minimum_per_run.csv"):
        endpoint, replicate = row["endpoint"], int(row["replicate"])
        if replicate in rounds[endpoint]:
            raise ValueError(f"Duplicate replicate {replicate} for {endpoint}")
        rounds[endpoint][replicate] = minimum_budget(row)

    fig, axis = plt.subplots(figsize=(12, 5.3))
    fig.subplots_adjust(left=.235, right=.974, bottom=.227, top=.692)
    fig.text(.055, .930, "Bayesian budgets at the Fixed 9-question target",
             fontsize=21, fontweight="bold", color=INK)
    fig.text(.055, .871, "First Bayesian budget with RMSE at or below the Fixed 9-question target",
             fontsize=11, color=MUTED)

    unreached_x, count_x = 10.16, 11.49
    axis.set_xlim(2.65, 12.05)
    axis.set_ylim(-.5, 3.5)
    axis.axvspan(9.55, 10.77, facecolor="#F3F5F7", zorder=0)
    axis.set_xticks([*BUDGETS, unreached_x], labels=[*map(str, BUDGETS), "Not reached"])
    axis.set_yticks(range(3, -1, -1), labels=[title for _, title, *_ in ENDPOINTS])
    axis.tick_params(axis="x", length=0, pad=8, labelsize=10.3)
    axis.tick_params(axis="y", length=0, pad=15, labelsize=11)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=.65)
    axis.vlines(9, ymin=-.5, ymax=3.5, linewidth=1.05, linestyles=(0, (3, 3)), color=FIXED, alpha=.7)
    axis.spines[:].set_visible(False)
    axis.text(count_x, 3.63, "Runs reaching\ntarget", ha="center", va="bottom",
              fontsize=9.3, color=MUTED, linespacing=1.12)

    for y, (endpoint, _, _, _) in zip(range(3, -1, -1), ENDPOINTS, strict=True):
        if set(rounds[endpoint]) != set(range(1, 11)):
            raise ValueError(f"Expected ten paired runs for {endpoint}")
        if y in {3, 1}:
            axis.axhspan(y - .5, y + .5, xmin=0, xmax=.732, facecolor=LIGHT_BLUE, zorder=.2)
        axis.axhline(y - .5, linewidth=.7, color=GRID, zorder=1)
        hits = Counter(rounds[endpoint].values())
        for budget, count in hits.items():
            x = unreached_x if budget is None else budget
            color = UNREACHED if budget is None else BAYESIAN
            scatter_replicates(axis, x, y - .19, count, color)
        threshold = pooled[endpoint]
        axis.scatter([unreached_x if threshold is None else threshold], [y + .187], s=82,
                     marker="D", color=UNREACHED if threshold is None else INK,
                     edgecolors="white", linewidths=.8, zorder=4)
        axis.text(count_x, y, f"{10 - hits[None]}/10", ha="center", va="center",
                  fontsize=10.5, color=INK)

    legend_items = [
        Line2D([], [], marker="D", linestyle="none", markeredgecolor="white", color=INK,
               markersize=8.3, label="Pooled across runs"),
        Line2D([], [], marker="o", linestyle="none", color=BAYESIAN, markersize=4.8,
               label="Individual paired run"),
    ]
    fig.legend(handles=legend_items, loc="upper left", bbox_to_anchor=(.048, .844),
               frameon=False, ncols=2, fontsize=10.7, columnspacing=2.15, handletextpad=.45)
    fig.text(.535, .103, "Questions per respondent", ha="center", fontsize=12, color=INK)
    fig.text(.055, .034, "Panel MMNL joint requires both the mean and random SD thresholds at the same budget.",
             color=MUTED, fontsize=9.7)
    save(fig, destination, "figure_fixed_9_target")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--destination", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "pdf.fonttype": 42, "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10,
    }):
        plot_curves(args.source, args.destination)
        plot_minimum(args.source, args.destination)


if __name__ == "__main__":
    main()
