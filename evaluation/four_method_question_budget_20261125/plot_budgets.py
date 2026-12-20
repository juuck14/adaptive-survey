#!/usr/bin/env python3
"""Plot parameter-recovery RMSE against question budget.

Reads budget_overview.csv produced by summarize_budgets.py. The PNG path is
required explicitly, so running against an incomplete pilot cannot accidentally
publish a placeholder in the results folder.

Example:
    python plot_budgets.py --input summary/budget_overview.csv --output curves.png
"""
from __future__ import annotations

import argparse
import csv
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / 'summary' / 'budget_overview.csv'

PANELS = (
    ('mnl', 'mean', 'mean_all', 'MNL: mean coefficients'),
    ('panel_mmnl', 'mean', 'mean_all', 'Panel MMNL: mean coefficients'),
    ('panel_mmnl', 'random_sd', 'random_sd_all', 'Panel MMNL: random SDs'),
)
METHODS = {
    'fixed': ('Fixed', '#0072B2', 'o'),
    'bayesian': ('Bayesian', '#D55E00', 's'),
    'non_graph': ('Non-graph', '#009E73', '^'),
    'graph': ('GNN', '#7B3294', 'D'),
}


def read_data(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    required = {'budget', 'generator', 'method', 'family', 'group', 'pooled_rmse'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f'{path} is empty or lacks columns: {sorted(required)}')
    result = {}
    panel_keys = {p[:3] for p in PANELS}
    for row in rows:
        panel = (row['generator'], row['family'], row['group'])
        method = row['method']
        if panel not in panel_keys or method not in METHODS:
            continue
        raw_budget = float(row['budget'])
        value = float(row['pooled_rmse'])
        if not math.isfinite(raw_budget) or not raw_budget.is_integer() or raw_budget < 1:
            raise ValueError(f'Invalid budget: {row["budget"]!r}')
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid pooled RMSE: {row["pooled_rmse"]!r}')
        key = (panel, method, int(raw_budget))
        if key in result:
            raise ValueError(f'Duplicate panel/method/budget row: {key}')
        result[key] = value
    if not result:
        raise ValueError(f'{path} contains no rows for the three supported panels')
    return result


def plot(data, output):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.5), constrained_layout=True)
    present_methods, has_target = set(), False
    for ax, (generator, family, group, title) in zip(axes, PANELS):
        panel = (generator, family, group)
        panel_budgets = sorted({k for p, _m, k in data if p == panel})
        for method, (_label, color, marker) in METHODS.items():
            points = sorted((k, value) for (p, m, k), value in data.items() if p == panel and m == method)
            if points:
                present_methods.add(method)
                ax.plot([p[0] for p in points], [p[1] for p in points],
                        color=color, marker=marker, linewidth=1.8, markersize=5.5)
        target = data.get((panel, 'fixed', 9))
        if target is not None:
            has_target = True
            ax.axhline(target, color='#555555', linestyle='--', linewidth=1.2, zorder=0)
        elif panel_budgets:
            warnings.warn(f'Fixed 9 target absent in {title}; target line omitted')
        if not panel_budgets:
            ax.text(.5, .5, 'No completed results', ha='center', va='center', transform=ax.transAxes, color='#555555')
        else:
            ax.set_xticks(panel_budgets)
            if len(panel_budgets) == 1:
                ax.set_xlim(panel_budgets[0] - .75, panel_budgets[0] + .75)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Question budget (K)')
        ax.set_ylabel('Pooled RMSE (lower is better)')
        ax.grid(axis='y', linestyle=':', linewidth=.7, alpha=.55)
        ax.spines[['top', 'right']].set_visible(False)
    handles = [Line2D([0], [0], color=color, marker=marker, linewidth=1.8, markersize=5.5, label=label)
               for method, (label, color, marker) in METHODS.items() if method in present_methods]
    if has_target:
        handles.append(Line2D([0], [0], color='#555555', linestyle='--', linewidth=1.2, label='Fixed, K = 9'))
    if handles:
        fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, format='png')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT, help='budget_overview.csv')
    parser.add_argument('--output', type=Path, required=True, help='Explicit output PNG path')
    args = parser.parse_args()
    if args.output.suffix.lower() != '.png':
        parser.error('--output must be a .png path')
    data = read_data(args.input)
    plot(data, args.output)
    print(f'Wrote {args.output} from {args.input}')


if __name__ == '__main__':
    main()
