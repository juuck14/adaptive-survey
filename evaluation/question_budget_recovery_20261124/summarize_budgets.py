#!/usr/bin/env python3
"""Summarize parameter-recovery results for available question budgets.

Input: budget_03 ... budget_09, with estimates.csv, per_run.csv,
per_coefficient.csv and overview.csv in each complete budget directory. A missing
or incomplete budget is skipped; an existing complete budget_09 takes precedence
over the separate 9-question reference directory. Only estimates.csv drives the
calculations; the other files are checked for availability and run-level RMSE.

This program does not infer equal survey respondents from replicate IDs: the
upstream experiment must verify that replicate IDs identify paired samples.
No files are written unless --output-dir is explicitly given. With that option
available summary CSV tables and a manifest are written to the chosen directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / 'parameter_recovery_three_methods_20261124'
REQUIRED = ('estimates.csv', 'per_run.csv', 'per_coefficient.csv', 'overview.csv')
TOL = 1e-12


def read_csv(path):
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def complete(path):
    return path.is_dir() and all((path / f).is_file() for f in REQUIRED)


def fnum(value, label):
    try:
        num = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{label}: not numeric: {value!r}') from exc
    if not math.isfinite(num):
        raise ValueError(f'{label}: nonfinite: {value!r}')
    return num


def budget_sources(root, reference):
    sources, skipped = {}, []
    for budget in range(3, 10):
        directory = root / f'budget_{budget:02d}'
        if complete(directory):
            sources[budget] = directory
        elif budget == 9 and complete(reference):
            sources[budget] = reference
            if directory.exists():
                skipped.append(f'{directory}: incomplete; using reference for budget 9')
        elif directory.exists():
            skipped.append(f'{directory}: incomplete; skipped')
    if not sources:
        raise ValueError('No complete budget folders or complete 9-question reference found')
    return sources, skipped


def coefficient_groups(family, name):
    if family == 'mean':
        if name.startswith('ASC_') or name.startswith('NONE_'):
            kind = 'constants'
        elif 'x' in name:
            kind = 'interactions'
        else:
            kind = 'airport_main_effects'
        return ('mean_all', kind)
    if family == 'random_sd':
        groups = ['random_sd_all', f'random_sd::{name}']
        if name != 'NONE_ASC':
            groups.append('random_sd_excl_NONE_ASC')
        return tuple(groups)
    raise ValueError(f'Unexpected parameter family {family!r}')


def load_budget(budget, directory):
    estimates = read_csv(directory / 'estimates.csv')
    if not estimates:
        raise ValueError(f'{directory}: estimates.csv has no rows')
    run_rows = read_csv(directory / 'per_run.csv')
    if not run_rows or not read_csv(directory / 'overview.csv') or not read_csv(directory / 'per_coefficient.csv'):
        raise ValueError(f'{directory}: one or more summary files are empty')
    rows, seen = [], set()
    for r in estimates:
        for column in ('replicate', 'generator', 'method', 'family', 'coefficient', 'reference', 'estimate', 'error'):
            if not r.get(column, '').strip():
                raise ValueError(f'{directory}: missing {column} in estimates')
        try:
            rep = int(r['replicate'])
        except ValueError as exc:
            raise ValueError(f'{directory}: replicate must be integer: {r["replicate"]}') from exc
        generator, method, family, coefficient = (r[c].strip() for c in ('generator', 'method', 'family', 'coefficient'))
        key = (rep, generator, method, family, coefficient)
        if key in seen:
            raise ValueError(f'{directory}: duplicate estimate: {key}')
        seen.add(key)
        estimate = fnum(r['estimate'], str(key)); reference = fnum(r['reference'], str(key))
        error = fnum(r['error'], str(key))
        if not math.isclose(estimate - reference, error, rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError(f'{directory}: error != estimate - reference for {key}')
        for group in coefficient_groups(family, coefficient):
            rows.append(dict(budget=budget, replicate=rep, generator=generator, method=method,
                             family=family, group=group, coefficient=coefficient,
                             reference=reference, error=error))

    # Validate every per-run overall family RMSE against estimate-level errors.
    overall = defaultdict(list)
    for row in rows:
        if row['group'] in ('mean_all', 'random_sd_all'):
            overall[(row['replicate'], row['generator'], row['method'], row['family'])].append(row['error'])
    seen_runs = set()
    for rr in run_rows:
        key = (int(rr['replicate']), rr['generator'], rr['method'], rr['family'])
        if key in seen_runs or key not in overall:
            raise ValueError(f'{directory}: duplicate or unmatched per_run entry {key}')
        seen_runs.add(key)
        if not math.isclose(rmse(overall[key]), fnum(rr['rmse'], str(key)), rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError(f'{directory}: per_run RMSE disagrees with estimates for {key}')
    if seen_runs != set(overall):
        raise ValueError(f'{directory}: missing per_run rows: {set(overall) - seen_runs}')
    return rows


def rmse(values):
    if not values:
        raise ValueError('Cannot compute RMSE of an empty set')
    return math.sqrt(mean(v * v for v in values))


def grouped(rows):
    result = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        key = (r['budget'], r['generator'], r['method'], r['family'], r['group'])
        result[key][r['replicate']][r['coefficient']] = (r['error'], r['reference'])
    # A coefficient missing in one round would silently change the target metric.
    for key, rounds in result.items():
        sets = [set(v) for v in rounds.values()]
        if any(s != sets[0] for s in sets[1:]):
            raise ValueError(f'Unequal coefficient set across rounds for {key}')
        for coefficient in sets[0]:
            refs = [v[coefficient][1] for v in rounds.values()]
            if any(not math.isclose(x, refs[0], rel_tol=1e-9, abs_tol=1e-10) for x in refs[1:]):
                raise ValueError(f'Reference varies by round for {key}, {coefficient}')
    return dict(result)


def stats(rounds, selected=None):
    reps = sorted(rounds) if selected is None else sorted(selected)
    if not reps:
        raise ValueError('No rounds selected')
    coeffs = sorted(rounds[reps[0]])
    errors = [rounds[r][c][0] for r in reps for c in coeffs]
    biases = [mean(rounds[r][c][0] for r in reps) for c in coeffs]
    return dict(n_replicates=len(reps), n_parameters=len(coeffs),
                signed_mean_bias=mean(errors), mean_abs_coefficient_bias=mean(abs(x) for x in biases),
                pooled_rmse=rmse(errors), mean_round_rmse=mean(rmse([rounds[r][c][0] for c in coeffs]) for r in reps))


def assert_comparable(a, b, ka, kb, reps):
    for r in reps:
        if set(a[r]) != set(b[r]):
            raise ValueError(f'Parameter sets differ for paired round {r}: {ka} versus {kb}')
        for c in a[r]:
            if not math.isclose(a[r][c][1], b[r][c][1], rel_tol=1e-9, abs_tol=1e-10):
                raise ValueError(f'Reference differs for round {r}, {c}: {ka} versus {kb}')


def identity(key):
    budget, generator, method, family, group = key
    return dict(budget=budget, generator=generator, method=method, family=family, group=group)


def compare_group(data, key, baseline_key, label):
    a, b = data[key], data[baseline_key]
    paired = sorted(set(a) & set(b))
    if not paired:
        return None
    assert_comparable(a, b, key, baseline_key, paired)
    per_round = []
    for rep in paired:
        ar, br = stats(a, [rep])['pooled_rmse'], stats(b, [rep])['pooled_rmse']
        delta = ar - br
        per_round.append({**identity(key), 'baseline': label, 'baseline_budget': baseline_key[0],
                          'replicate': rep, 'method_rmse': ar, 'fixed_rmse': br,
                          'rmse_delta': delta, 'relative_delta_pct': None if br == 0 else 100 * delta / br,
                          'outcome': 'win' if delta < -TOL else 'loss' if delta > TOL else 'tie'})
    a_total, b_total = stats(a, paired), stats(b, paired)
    delta = a_total['pooled_rmse'] - b_total['pooled_rmse']
    summary = {**identity(key), 'baseline': label, 'baseline_budget': baseline_key[0],
               'n_paired': len(paired), 'n_method_only': len(set(a)-set(b)),
               'n_fixed_only': len(set(b)-set(a)), 'n_wins': sum(x['outcome']=='win' for x in per_round),
               'n_ties': sum(x['outcome']=='tie' for x in per_round),
               'n_losses': sum(x['outcome']=='loss' for x in per_round),
               'method_pooled_rmse': a_total['pooled_rmse'], 'fixed_pooled_rmse': b_total['pooled_rmse'],
               'pooled_delta': delta, 'pooled_relative_delta_pct': None if b_total['pooled_rmse']==0 else 100*delta/b_total['pooled_rmse'],
               'mean_paired_round_delta': mean(x['rmse_delta'] for x in per_round)}
    return per_round, summary


def min_budget(data, generator, method, family, group):
    baseline_key = (9, generator, 'fixed', family, group)
    if baseline_key not in data:
        return None, []
    candidates = sorted(k for k in data if k[1:] == (generator, method, family, group))
    if not candidates:
        return None, []
    # Use the identical rounds for all candidate budgets and their Fixed9 target.
    common = set(data[baseline_key])
    for k in candidates:
        common &= set(data[k])
    if not common:
        return None, []
    reps = sorted(common)
    for k in candidates:
        assert_comparable(data[k], data[baseline_key], k, baseline_key, reps)

    def evaluate(selected):
        target = stats(data[baseline_key], selected)['pooled_rmse']
        values = [(k[0], stats(data[k], selected)['pooled_rmse']) for k in candidates]
        qualifying = [b for b, x in values if x <= target + TOL]
        return (min(qualifying) if qualifying else None), target

    full_min, full_target = evaluate(reps)
    loo = []
    if len(reps) >= 2:
        for omitted in reps:
            selected = [r for r in reps if r != omitted]
            minimum, threshold = evaluate(selected)
            loo.append(dict(generator=generator, method=method, family=family, group=group,
                            omitted_replicate=omitted, n_remaining=len(selected),
                            fixed9_pooled_rmse=threshold, minimum_tested_budget=minimum,
                            threshold_met=minimum is not None))
    qualified = [r['minimum_tested_budget'] for r in loo if r['threshold_met']]
    summary = dict(generator=generator, method=method, family=family, group=group,
                   tested_budgets=';'.join(str(k[0]) for k in candidates),
                   common_replicates=';'.join(map(str, reps)), n_common=len(reps),
                   fixed9_pooled_rmse=full_target, minimum_tested_budget=full_min,
                   questions_saved_vs_fixed9=None if full_min is None else 9-full_min,
                   question_reduction_pct=None if full_min is None else 100*(9-full_min)/9,
                   loo_n=len(loo), loo_threshold_met=sum(r['threshold_met'] for r in loo),
                   loo_min_budget=min(qualified) if qualified else None,
                   loo_max_budget=max(qualified) if qualified else None,
                   note='Point estimate <= Fixed9, not equivalence; round matching assumed, not verified')
    return summary, loo


def joint_panel_min_budget(data, method):
    """Find smallest tested K meeting both Fixed9 targets on identical rounds.

    A joint minimum is explicitly evaluated at every available K; it is not the
    maximum of the two individual minima, since the curves can be nonmonotone.
    """
    generator = 'panel_mmnl'
    reference_mean = (9, generator, 'fixed', 'mean', 'mean_all')
    reference_sd = (9, generator, 'fixed', 'random_sd', 'random_sd_all')
    if reference_mean not in data or reference_sd not in data:
        return None, [], []
    mean_budgets = {k[0] for k in data if k[1:] == (generator, method, 'mean', 'mean_all')}
    sd_budgets = {k[0] for k in data if k[1:] == (generator, method, 'random_sd', 'random_sd_all')}
    budgets = sorted(mean_budgets & sd_budgets)
    if not budgets:
        return None, [], []
    excluded_budgets = sorted(mean_budgets ^ sd_budgets)
    common = set(data[reference_mean]) & set(data[reference_sd])
    for budget in budgets:
        common &= set(data[(budget, generator, method, 'mean', 'mean_all')])
        common &= set(data[(budget, generator, method, 'random_sd', 'random_sd_all')])
    if not common:
        return None, [], []
    reps = sorted(common)
    for budget in budgets:
        km = (budget, generator, method, 'mean', 'mean_all')
        ks = (budget, generator, method, 'random_sd', 'random_sd_all')
        assert_comparable(data[km], data[reference_mean], km, reference_mean, reps)
        assert_comparable(data[ks], data[reference_sd], ks, reference_sd, reps)

    def evaluate(selected):
        target_mean = stats(data[reference_mean], selected)['pooled_rmse']
        target_sd = stats(data[reference_sd], selected)['pooled_rmse']
        comparisons = []
        for budget in budgets:
            mean_rmse = stats(data[(budget, generator, method, 'mean', 'mean_all')], selected)['pooled_rmse']
            sd_rmse = stats(data[(budget, generator, method, 'random_sd', 'random_sd_all')], selected)['pooled_rmse']
            mean_meets = mean_rmse <= target_mean + TOL
            sd_meets = sd_rmse <= target_sd + TOL
            comparisons.append(dict(budget=budget, generator=generator, method=method,
                                    n_common=len(selected), fixed9_mean_rmse=target_mean,
                                    mean_rmse=mean_rmse, mean_delta=mean_rmse-target_mean,
                                    mean_relative_delta_pct=None if target_mean == 0 else 100*(mean_rmse-target_mean)/target_mean,
                                    mean_meets=mean_meets, fixed9_random_sd_rmse=target_sd,
                                    random_sd_rmse=sd_rmse, random_sd_delta=sd_rmse-target_sd,
                                    random_sd_relative_delta_pct=None if target_sd == 0 else 100*(sd_rmse-target_sd)/target_sd,
                                    random_sd_meets=sd_meets, joint_meets=mean_meets and sd_meets))
        eligible = [r['budget'] for r in comparisons if r['joint_meets']]
        return (min(eligible) if eligible else None), comparisons

    full_min, comparisons = evaluate(reps)
    loo = []
    if len(reps) >= 2:
        for omitted in reps:
            selected = [r for r in reps if r != omitted]
            minimum, evals = evaluate(selected)
            loo.append(dict(generator=generator, method=method, omitted_replicate=omitted,
                            n_remaining=len(selected), minimum_tested_budget=minimum,
                            threshold_met=minimum is not None,
                            passing_budgets=';'.join(str(r['budget']) for r in evals if r['joint_meets'])))
    qualified = [r['minimum_tested_budget'] for r in loo if r['threshold_met']]
    summary = dict(generator=generator, method=method, tested_budgets=';'.join(map(str, budgets)),
                   incomplete_group_budgets=';'.join(map(str, excluded_budgets)),
                   common_replicates=';'.join(map(str, reps)), n_common=len(reps),
                   fixed9_mean_rmse=comparisons[0]['fixed9_mean_rmse'],
                   fixed9_random_sd_rmse=comparisons[0]['fixed9_random_sd_rmse'],
                   minimum_tested_budget=full_min,
                   questions_saved_vs_fixed9=None if full_min is None else 9-full_min,
                   question_reduction_pct=None if full_min is None else 100*(9-full_min)/9,
                   passing_budgets=';'.join(str(r['budget']) for r in comparisons if r['joint_meets']),
                   loo_n=len(loo), loo_threshold_met=sum(r['threshold_met'] for r in loo),
                   loo_min_budget=min(qualified) if qualified else None,
                   loo_max_budget=max(qualified) if qualified else None,
                   note='Both point estimates <= corresponding Fixed9; not statistical equivalence')
    return summary, comparisons, loo


def summarize(root=ROOT, reference=REFERENCE):
    sources, skipped = budget_sources(Path(root), Path(reference))
    rows = []
    for budget, directory in sorted(sources.items()):
        rows.extend(load_budget(budget, directory))
    data = grouped(rows)
    overview = [{**identity(key), **stats(value)} for key, value in sorted(data.items())]
    paired_rounds, paired_summary = [], []
    for key in sorted(data):
        budget, generator, method, family, group = key
        for label, reference_budget in (('fixed_same_budget', budget), ('fixed_9', 9)):
            other = (reference_budget, generator, 'fixed', family, group)
            if other not in data:
                continue
            result = compare_group(data, key, other, label)
            if result is not None:
                rounds, summary = result
                paired_rounds.extend(rounds); paired_summary.append(summary)
    minima, loo = [], []
    dimensions = sorted(set(k[1:] for k in data))
    for generator, method, family, group in dimensions:
        minimum, diagnostics = min_budget(data, generator, method, family, group)
        if minimum is not None:
            minima.append(minimum); loo.extend(diagnostics)
    joint_minima, joint_comparisons, joint_loo = [], [], []
    for method in sorted({k[2] for k in data if k[1] == 'panel_mmnl'}):
        minimum, comparisons, diagnostics = joint_panel_min_budget(data, method)
        if minimum is not None:
            joint_minima.append(minimum); joint_comparisons.extend(comparisons); joint_loo.extend(diagnostics)
    coefficients = []
    for key, rounds in sorted(data.items()):
        for c in sorted(next(iter(rounds.values()))):
            err = [values[c][0] for values in rounds.values()]
            coefficients.append({**identity(key), 'coefficient': c,
                                 'reference': next(iter(rounds.values()))[c][1],
                                 'n_replicates': len(err), 'bias': mean(err), 'rmse': rmse(err)})
    manifest = dict(sources={str(k): str(v) for k, v in sources.items()}, skipped=skipped,
                    pairing='Replicate IDs are paired by key; equality of underlying respondents and design must be verified upstream.',
                    rmse='sqrt(mean squared errors across coefficients and paired replicate rounds)',
                    bias='signed mean error and mean absolute coefficient-specific bias are separate',
                    minima='smallest tested budget with pooled RMSE <= Fixed 9; not statistical equivalence',
                    minimum_comparison='same intersection of replicate IDs across all available candidate budgets and Fixed9',
                    joint_panel='each tested K meets both panel mean_all and random_sd_all Fixed9 thresholds; all K compared on common rounds; nonmonotonicity allowed',
                    matched_reference='paired summaries use each comparison-specific intersection; counts report unmatched rounds')
    return {'budget_overview': overview, 'per_coefficient': coefficients,
            'paired_rounds': paired_rounds, 'paired_summary': paired_summary,
            'minimum_budget': minima, 'minimum_budget_loo': loo,
            'joint_panel_budget_comparison': joint_comparisons,
            'joint_panel_minimum_budget': joint_minima,
            'joint_panel_minimum_budget_loo': joint_loo, 'manifest': manifest}


def write_results(results, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        if name == 'manifest':
            (output_dir / 'manifest.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
            continue
        if not rows:
            continue
        with (output_dir / f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=ROOT)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE)
    parser.add_argument('--output-dir', type=Path, help='Write CSVs and manifest only when supplied')
    args = parser.parse_args()
    results = summarize(args.input_root, args.reference_root)
    if args.output_dir:
        write_results(results, args.output_dir)
    print(json.dumps({'manifest': results['manifest'],
                      'row_counts': {k: len(v) for k, v in results.items() if k != 'manifest'},
                      'overview_main': [x for x in results['budget_overview'] if x['group'] in ('mean_all', 'random_sd_all')]},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
