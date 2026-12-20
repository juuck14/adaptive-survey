"""Fit an independent empirical-Bayes population prior from HUMAN TRAINING IDs.

Demo mode is for integration testing only, NOT final test or performance claims.
No train/test split is generated for the actual study.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from choice_model import FEATURE_NAMES, RANDOM_FEATURE_CANDIDATES
from human_sp_data import DEFAULT_HUMAN_XLSX, load_human_survey, to_design_arrays
from population_fit import fit_population


def read_train_ids(path):
    text=Path(path).read_text(encoding='utf-8-sig').strip()
    if not text:raise ValueError('Empty training IDs file')
    lines=[v.strip() for v in text.splitlines() if v.strip()]
    if lines[0].lower().startswith(('respondent_id,','id,')):
        return [v.strip().split(',')[0] for v in lines[1:]]
    if lines[0].lower() in ('respondent_id','id'):
        return lines[1:]
    return [v.split(',')[0].strip() for v in lines]


def demo_ids(survey, seed, per_block):
    rng=np.random.default_rng(seed)
    result=[]
    for block in range(1,7):
        candidates=[uid for uid,b in zip(survey.respondent_ids,survey.blocks) if b==block]
        if per_block>len(candidates):raise ValueError('Demo subset exceeds block size')
        result.extend(rng.choice(candidates,size=per_block,replace=False).tolist())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo',action='store_true',help='Small HUMAN subset only; not a valid final model')
    source.add_argument('--train-ids',type=Path,help='Common respondent-level training IDs, one ID per line')
    parser.add_argument('--xlsx',type=Path,default=DEFAULT_HUMAN_XLSX)
    parser.add_argument('--random-features',default='NONE_ASC',
                        help='Comma-separated candidate random-effect feature names, provisional until validation')
    parser.add_argument('--demo-per-block',type=int,default=6)
    parser.add_argument('--draws',type=int,default=24)
    parser.add_argument('--maxiter',type=int,default=80)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--output',type=Path,default=None)
    args=parser.parse_args()
    names=tuple(n.strip() for n in args.random_features.split(',') if n.strip())
    if not names or len(set(names))!=len(names) or any(n not in RANDOM_FEATURE_CANDIDATES for n in names):
        parser.error('Invalid random-features; use comma-separated unique valid feature names')
    survey=load_human_survey(args.xlsx)
    ids=demo_ids(survey,args.seed,args.demo_per_block) if args.demo else read_train_ids(args.train_ids)
    if len(ids)!=len(set(ids)):
        parser.error('Duplicate training IDs')
    X,Z,y=to_design_arrays(survey, ids, names)
    print(f'Human-only fitting: {len(ids)} people, {len(ids)*9} choice tasks, {len(names)} random effects',flush=True)
    print('Mode:', 'DEMO - NOT FOR EVALUATION' if args.demo else 'TRAINING IDS PROVIDED')
    result=fit_population(X,Z,y,draws=args.draws,seed=args.seed,maxiter=args.maxiter)
    path=args.output or Path('outputs/demo_human_prior.json' if args.demo else 'outputs/human_prior_train.json')
    if path.exists():raise FileExistsError(f'Output exists: {path}; choose --output to avoid overwriting')
    path.parent.mkdir(parents=True,exist_ok=True)
    payload={
        'model_type':'human_only_empirical_bayes_simulated_mixed_logit',
        'not_full_hierarchical_posterior':True,
        'demonstration_only':bool(args.demo),
        'generator_coefficients_used':False,
        'feature_names':list(FEATURE_NAMES),
        'fixed_beta':result.beta.tolist(),
        'random_names':list(names),
        'random_prior_mean':[0.]*len(names),
        'random_prior_covariance':np.diag(result.std**2).tolist(),
        'population_random_std':result.std.tolist(),
        'n_train_people':len(ids),
        'n_train_choice_tasks':len(ids)*9,
        'training_id_sha256':sha256('\n'.join(sorted(ids)).encode()).hexdigest(),
        'seed':args.seed,'integration_draws':args.draws,
        'optimization_maxiter':args.maxiter,
        'optimization_iterations':result.iterations,
        'optimizer_converged':result.converged,
        'optimizer_message':result.message,
        'train_simulated_marginal_log_likelihood':result.marginal_log_likelihood,
        'random_feature_selection':'provisional; must be tuned using validation data only',
    }
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Optimization converged:',result.converged,'iterations:',result.iterations)
    print('Estimated individual preference std:',dict(zip(names,np.round(result.std,4))))
    print('Saved:',path)
    if not result.converged:print('WARNING: optimizer did not converge; do not use this fit as final.')
    if args.demo:print('NOTE: this is a small-subset training smoke test, NOT final prior or evaluation.')

if __name__=='__main__':main()
