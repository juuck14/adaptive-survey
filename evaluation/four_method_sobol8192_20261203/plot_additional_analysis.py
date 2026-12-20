"""Plot budget-by-budget RMSE alongside each Fixed nine-question benchmark."""

import argparse
from pathlib import Path

import numpy as np

from plot_budget_comparison import BUDGETS, PANEL_DRAWS, REPLICATES, read_rows
from matplotlib import pyplot as plt


HERE = Path(__file__).resolve().parent
DEFAULT_STEM = HERE / "additional_analysis_budget_rmse"
PANELS = (
    ("mnl", "mean", "MNL: mean coefficients"),
    ("panel_mmnl", "mean", "Panel MMNL: mean coefficients"),
    ("panel_mmnl", "random_sd", "Panel MMNL: random SDs"),
)
METHODS = {
    "fixed": ("Fixed", "#0072B2", "o"),
    "bayesian": ("Bayesian", "#D55E00", "s"),
    "non_graph": ("Non-graph", "#009E73", "^"),
    "graph": ("GNN", "#7B3294", "D"),
}


def load_curves(path, panel_draws=PANEL_DRAWS):
    values = {}
    for row in read_rows(path):
        generator, family, method = (row[key] for key in ("generator", "family", "method"))
        budget = int(row["budget"])
        key = generator, family, method, budget
        rmse = float(row["pooled_rmse"])
        if key in values or not np.isfinite(rmse) or rmse < 0:
            raise ValueError(f"Invalid or duplicate RMSE for {key}")
        if int(row["n_replicates"]) != len(REPLICATES):
            raise ValueError(f"Incorrect number of simulations for {key}")
        if generator == "panel_mmnl":
            draw_count = row.get("sobol_draws")
            # The original 2,048-point summary predates the draw-count column.
            if draw_count is None and panel_draws == 2_048:
                draw_count = "2048"
            if draw_count != str(panel_draws):
                raise ValueError(f"Incorrect Panel MMNL draw count for {key}")
        values[key] = rmse
    expected = {(generator, family, method, budget)
                for generator, family, _ in PANELS
                for method in METHODS for budget in BUDGETS}
    if set(values) != expected:
        raise ValueError("Expected complete 3–9 question curves for four methods and three endpoints")
    return values


def plot(values, output_stem=DEFAULT_STEM):
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 4.5), layout="constrained")
    for axis, (generator, family, title) in zip(axes, PANELS, strict=True):
        initial = [values[generator, family, method, 3] for method in METHODS]
        if max(initial) - min(initial) > 1e-12:
            raise ValueError(f"The shared initial RMSE differs for {generator}, {family}")
        for method, (label, color, marker) in METHODS.items():
            rmse = [values[generator, family, method, budget] for budget in BUDGETS]
            axis.plot(BUDGETS, rmse, label=label, color=color, marker=marker,
                      linewidth=1.8, markersize=5.5)
        axis.axhline(values[generator, family, "fixed", 9], label="Fixed, K = 9",
                     color="#555555", linestyle="--", linewidth=1.2, zorder=0)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Question budget (K)")
        axis.set_ylabel("Pooled RMSE (lower is better)")
        axis.set_xticks(BUDGETS)
        axis.grid(axis="y", linestyle=":", linewidth=.7, alpha=.55)
        axis.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(handles), frameon=False)
    figure.savefig(output_stem.with_suffix(".png"), dpi=200)
    figure.savefig(output_stem.with_suffix(".pdf"))
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "budget_curves.csv")
    parser.add_argument("--sobol-draws", type=int, default=PANEL_DRAWS)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_STEM)
    args = parser.parse_args()
    with plt.rc_context({
        "font.family": "DejaVu Sans", "pdf.fonttype": 42, "figure.facecolor": "white",
        "axes.facecolor": "white",
    }):
        plot(load_curves(args.input, args.sobol_draws), args.output_stem)
