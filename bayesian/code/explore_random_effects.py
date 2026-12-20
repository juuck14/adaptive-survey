"""Exploratory TRAIN-ONLY model fits with ONE added random effect per model.

No model is selected here. Training marginal log likelihood cannot replace
respondent-held-out validation, and demo estimates are not study results.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from choice_model import ATTRIBUTES
from fit_human_prior import demo_ids, read_train_ids
from human_sp_data import DEFAULT_HUMAN_XLSX, load_human_survey, to_design_arrays
from population_fit import fit_population
from random_effect_diagnostics import feature_diagnostics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--demo',action='store_true')
    g.add_argument('--train-ids',type=Path)
    p.add_argument('--xlsx',type=Path,default=DEFAULT_HUMAN_XLSX)
    p.add_argument('--candidates',default='DNS_B,ENG_B,ENV_2',
       help='Comma-separated survey attribute columns (not selected using generator estimates)')
    p.add_argument('--draws',type=int,default=24)
    p.add_argument('--maxiter',type=int,default=100)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--demo-per-block',type=int,default=6)
    p.add_argument('--output',type=Path,default=Path('outputs/random_effect_exploration_demo.csv'))
    args=p.parse_args()
    attrs=tuple(v.strip() for v in args.candidates.split(',') if v.strip())
    if not attrs or len(attrs)!=len(set(attrs)) or any(f not in ATTRIBUTES for f in attrs):
        p.error('Candidates must be distinct SP attribute columns, e.g. DNS_B,ENG_B,ENV_2')
    if args.output.exists():p.error(f'Output exists: {args.output}; choose another --output')
    survey=load_human_survey(args.xlsx)
    ids=demo_ids(survey,args.seed,args.demo_per_block) if args.demo else read_train_ids(args.train_ids)
    diagnostics={d.feature:d for d in feature_diagnostics(survey,ids,attrs)}
    print(f"Exploratory fit: {'DEMO, NOT FOR RESEARCH' if args.demo else 'TRAINING IDs ONLY'}; people={len(ids)}, R={args.draws}, maxiter={args.maxiter}",flush=True)
    rows=[]
    specs=[('NONE_ASC',)]+[('NONE_ASC',name) for name in attrs]
    for names in specs:
        X,Z,y=to_design_arrays(survey,ids,names)
        print('Fitting',','.join(names),'...',flush=True)
        res=fit_population(X,Z,y,draws=args.draws,maxiter=args.maxiter,seed=args.seed)
        row={
          'mode':'DEMO_NOT_FOR_MODEL_SELECTION' if args.demo else 'TRAIN_ONLY_NOT_VALIDATED',
          'n_people':len(ids), 'n_choices':len(ids)*9,
          'random_features':','.join(names),
          'n_random_effects':len(names),
          'training_marginal_ll':round(res.marginal_log_likelihood,6),
          'optimization_converged':res.converged,
          'optimization_iterations':res.iterations,
          'random_effect_stds':','.join(f'{v:.6f}' for v in res.std),
          'added_feature_variation_fraction': diagnostics[names[-1]].variation_fraction if len(names)>1 else 1.0,
          'seed':args.seed,'integration_draws':args.draws,
        }
        rows.append(row)
        print(f"  converged={res.converged}, iter={res.iterations}, train_ll={res.marginal_log_likelihood:.3f}, std={np.round(res.std,4)}",flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Saved:',args.output)
    print('CAUTION: training likelihood is descriptive ONLY. Do NOT rank/select models until team-common validation IDs and held-out scores are available.')

if __name__=='__main__':main()
