"""Stage 6: joint random-effect fits on HUMAN TRAINING respondents only.

This compares *feasibility* and numerical sensitivity of pre-specified random
coefficient sets. It does NOT select a best model. No generator parameters,
validation outcomes, or synthetic response labels are accessed.

By default compare baseline, baseline + 3 service attributes, and baseline + 5
service attributes. The specific service attributes are provisional examples,
not findings about heterogeneity. The later study must choose features with
common train/validation IDs and a shared held-out evaluation procedure.
"""
from __future__ import annotations
import argparse
import csv
from itertools import combinations
from pathlib import Path
import numpy as np

from choice_model import RANDOM_FEATURE_CANDIDATES
from fit_human_prior import demo_ids, read_train_ids
from human_sp_data import DEFAULT_HUMAN_XLSX, load_human_survey, to_design_arrays
from population_fit import fit_population
from random_effect_diagnostics import feature_diagnostics

# Deliberately NOT the random-effect list from the response generator.
# Illustrative group-diverse candidates for checking multi-dimensional fitting.
DEFAULT_SPECS = (
    ('NONE_ASC',),
    ('NONE_ASC', 'DNS_B', 'ENG_B', 'ENV_2'),
    ('NONE_ASC', 'DNS_B', 'MSA_P', 'WIFI_B', 'ENG_B', 'ENV_2'),
)


def parse_specs(text: str | None):
    if text is None:
        return DEFAULT_SPECS
    parsed = []
    for segment in text.split(';'):
        features = tuple(s.strip() for s in segment.split(',') if s.strip())
        if not features:
            raise ValueError('Empty model specification (check semicolon separators)')
        if len(features) != len(set(features)):
            raise ValueError(f'Duplicate random effect in {features}')
        if any(n not in RANDOM_FEATURE_CANDIDATES for n in features):
            raise ValueError(f'Unknown random effect in {features}')
        parsed.append(features)
    if len(parsed) != len(set(parsed)):
        raise ValueError('Duplicate model specification')
    return tuple(parsed)


def design_rank_diagnostic(Z: np.ndarray):
    """Choice-invariant components removed before matrix-rank checks.

    Returns rank of centered random-effect columns and max absolute pairwise
    correlation. These are DESIGN diagnostics, not evidence that variance
    parameters are estimable or positive.
    """
    centered = Z - Z.mean(axis=2, keepdims=True)
    V = centered.reshape(-1, Z.shape[-1])
    scales = np.sqrt((V ** 2).sum(axis=0))
    s = np.linalg.svd(V, full_matrices=False, compute_uv=False)
    tol = np.finfo(float).eps * max(V.shape) * (s[0] if len(s) else 0.)
    rank = int(np.sum(s > tol))
    condition = float(s[0] / s[-1]) if len(s) and s[-1] > tol else float('inf')
    if Z.shape[-1] <= 1:
        maxcorr = 0.
    else:
        norm = np.maximum(scales, np.finfo(float).tiny)
        corr = V.T @ V / norm[:, None] / norm[None, :]
        maxcorr = float(max(abs(corr[i, j]) for i, j in combinations(range(Z.shape[-1]), 2)))
    return rank, condition, maxcorr


def make_diagnostics(survey, ids, specs):
    names = sorted(set(n for spec in specs for n in spec))
    return {item.feature: item for item in feature_diagnostics(survey, ids, names)}


def parse_seeds(text):
    seeds = [int(part.strip()) for part in text.split(',') if part.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('At least one distinct integer seed required')
    if any(n < 0 for n in seeds):
        raise ValueError('Seeds must be nonnegative')
    return seeds


def run(survey, ids, specs, *, seeds, draws, maxiter):
    diag = make_diagnostics(survey, ids, specs)
    rows = []
    for spec in specs:
        X, Z, y = to_design_arrays(survey, ids, spec)
        rank, condition, maxcorr = design_rank_diagnostic(Z)
        diff = [diag[n].variation_fraction for n in spec]
        warnings = []
        if rank != len(spec):
            warnings.append('RANK_DEFICIENT_DESIGN')
        if maxcorr >= 0.95:
            warnings.append('HIGH_DESIGN_CORRELATION')
        if condition > 1e4:
            warnings.append('POOR_DESIGN_CONDITION')
        for seed in seeds:
            print(f'Fitting {",".join(spec)} | seed={seed}, draws={draws} ...', flush=True)
            result = fit_population(X, Z, y, seed=seed, draws=draws, maxiter=maxiter)
            flags = list(warnings)
            if not result.converged:
                flags.append('OPTIMIZER_NOT_CONVERGED')
            if np.any(result.std < np.exp(-4.45)) or np.any(result.std > np.exp(1.55)):
                flags.append('STD_NEAR_BOUND')
            if not np.isfinite(result.beta).all() or not np.isfinite(result.std).all():
                flags.append('NONFINITE_COEFFICIENT')
            row = {
                'random_features': ','.join(spec),
                'n_random_effects': len(spec),
                'n_people': len(ids),
                'n_choice_tasks': y.size,
                'integration_seed': seed,
                'integration_draws': draws,
                'maxiter': maxiter,
                'optimizer_converged': bool(result.converged),
                'optimizer_iterations': result.iterations,
                'training_simulated_marginal_ll': round(result.marginal_log_likelihood, 6),
                'random_std': ','.join(f'{v:.6g}' for v in result.std),
                'fixed_beta_l2': round(float(np.linalg.norm(result.beta)), 6),
                'design_rank': rank,
                'design_dimension': len(spec),
                'design_condition': round(condition, 4) if np.isfinite(condition) else 'inf',
                'max_abs_design_correlation': round(maxcorr, 6),
                'min_within_task_variation': round(min(diff), 6),
                'warnings': ';'.join(flags) if flags else 'NONE',
            }
            rows.append(row)
            print(f'  converged={result.converged}, train_ll={result.marginal_log_likelihood:.3f}, '
                  f'random_std={np.round(result.std, 4)}, flags={row["warnings"]}', flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo', action='store_true', help='Small demonstration subset, NOT model selection')
    source.add_argument('--train-ids', type=Path, help='Team-common TRAIN respondent IDs only')
    p.add_argument('--xlsx', type=Path, default=DEFAULT_HUMAN_XLSX)
    p.add_argument('--models', default=None, help='Semicolon-separated specs; e.g. "NONE_ASC;NONE_ASC,DNS_B,WIFI_H"')
    p.add_argument('--seeds', default='2026', help='Comma-separated numerical integration seeds')
    p.add_argument('--draws', type=int, default=32)
    p.add_argument('--maxiter', type=int, default=100)
    p.add_argument('--demo-per-block', type=int, default=6)
    p.add_argument('--seed', type=int, default=2026, help='Controls demonstration respondent sampling only')
    p.add_argument('--output', type=Path, default=Path('outputs/joint_random_effects_demo.csv'))
    args = p.parse_args()
    try:
        specs = parse_specs(args.models)
        seeds = parse_seeds(args.seeds)
    except ValueError as exc:
        p.error(str(exc))
    if args.draws < 4 or args.maxiter < 1:
        p.error('draws>=4 and maxiter>=1 required')
    if args.output.exists():
        p.error(f'Output exists: {args.output}; choose another --output')
    survey = load_human_survey(args.xlsx)
    ids = demo_ids(survey, args.seed, args.demo_per_block) if args.demo else read_train_ids(args.train_ids)
    if not ids or len(ids) != len(set(ids)):
        p.error('Training respondent IDs must be non-empty and unique')
    print('MODE:', 'SMALL DEMO, NOT FOR RESEARCH' if args.demo else 'TRAIN ID ANALYSIS, NOT VALIDATED')
    print(f'People={len(ids)}, specs={len(specs)}, seeds={len(seeds)}')
    rows = run(survey, ids, specs, seeds=seeds, draws=args.draws, maxiter=args.maxiter)
    for row in rows:
        row['analysis_mode'] = ('SMALL_DEMO_NOT_FOR_RESEARCH' if args.demo
                                else 'TRAIN_ONLY_NOT_VALIDATED')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Saved:', args.output)
    print('CAUTION: these are TRAINING-only diagnostic fits. No winner is selected.')
    print('Common validation respondent IDs and held-out predictive log-loss are required before model selection.')
    print('Numerical estimates depend on integration draws/seeds and the diagonal-Normal prior assumption.')


if __name__ == '__main__':
    main()
