"""Fit the Stage-6 empirical-Bayes mixed logit on Synthetic TRAIN ONLY.

Subsamples train UUIDs to keep simulated panel likelihood feasible. For each
sampled person, uses 9 *prespecified* questions from one of the three base
blocks (1/3/5), with deterministic balanced context assignment. No synthetic
Test/Validation UUIDs, generator coefficients, or hidden tastes are read.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from choice_model import ALTERNATIVES, FEATURE_NAMES, PERSON_FIELDS, RANDOM_FEATURE_CANDIDATES, build_fixed_matrix, build_random_matrix
from population_fit import fit_population
from synthetic_io import load_tasks, load_train_profiles, read_selected_responses, read_uuid_split


def fit(args):
    splits=read_uuid_split(args.split_manifest)
    if args.train_people<10:raise ValueError('Require at least 10 training people')
    train_ids=[uid for uid,split in splits.items() if split=='train']
    if len(train_ids)<args.train_people:raise ValueError('Training sample exceeds train split')
    rng=random.Random(args.seed)
    chosen=sorted(rng.sample(train_ids,args.train_people))
    tasks,_,_=load_tasks(args.handoff_dir)
    names=tuple(n.strip() for n in args.random_features.split(',') if n.strip())
    if not names or len(names)!=len(set(names)) or any(n not in RANDOM_FEATURE_CANDIDATES for n in names):
        raise ValueError('Invalid random feature names')
    profiles=load_train_profiles(args.profiles,chosen)
    blocks=[1,3,5]
    # Assign one base-block's 9 fixed tasks to each person, balanced across contexts.
    shuffled=chosen[:];rng.shuffle(shuffled)
    context_for={uid:['transfer','layover','stopover'][i%3] for i,uid in enumerate(shuffled)}
    ids_for={uid:[f'B{blocks[i%3]}_Q{j}' for j in range(1,10)] for i,uid in enumerate(shuffled)}
    # All sampled persons are guaranteed train UUIDs, and only their nine chosen
    # responses are retained. Never read evaluation responses for fitting.
    choice_col='mnl_choice' if args.generator=='mnl' else 'mmnl_choice'
    print('Reading synthetic TRAIN responses (streaming)...',flush=True)
    bank=read_selected_responses(args.train_responses,context_for,
                                 {uid:set(ids_for[uid]) for uid in chosen},choice_column=choice_col)
    n=len(shuffled);q=9;k=len(FEATURE_NAMES);d=len(names)
    X=np.empty((n,q,4,k));Z=np.empty((n,q,4,d)); y=np.empty((n,q),dtype=np.int64)
    for i,uid in enumerate(shuffled):
        person=profiles[uid]
        for j,tid in enumerate(ids_for[uid]):
            X[i,j]=build_fixed_matrix(tasks[tid],person)
            Z[i,j]=build_random_matrix(tasks[tid],person,names)
            y[i,j]=ALTERNATIVES.index(bank[uid][tid])
    print(f'Fitting Stage-6 simulated MMNL: {n} train people x {q} responses; '
          f'generator={args.generator}; random={names}; draws={args.draws}',flush=True)
    result=fit_population(X,Z,y,draws=args.draws,seed=args.seed,maxiter=args.maxiter)
    payload={
      'source':'synthetic_train', 'model_type':'empirical_bayes_simulated_panel_mixed_logit',
      'not_full_hierarchical_posterior':True,
      'generator_coefficients_used':False,'hidden_generator_tastes_used':False,
      'generator_type':args.generator,
      'feature_names':list(FEATURE_NAMES),
      'fixed_beta':result.beta.tolist(), 'random_names':list(names),
      'random_prior_mean':[0.]*d,
      'random_prior_covariance':np.diag(result.std**2).tolist(),
      'population_random_std':result.std.tolist(),
      'n_train_people':n,'n_train_choice_tasks':n*q,
      'training_id_sha256':hashlib.sha256('\n'.join(sorted(chosen)).encode()).hexdigest(),
      'train_responses_file':args.train_responses.name,
      'split_manifest_sha256':hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
      'training_question_rule':'one base block (1/3/5) per respondent, 9 questions, balanced across contexts',
      'seed':args.seed,'integration_draws':args.draws,'optimization_maxiter':args.maxiter,
      'optimizer_converged':result.converged,'optimizer_iterations':result.iterations,
      'optimizer_message':result.message,
      'train_simulated_marginal_log_likelihood':result.marginal_log_likelihood,
      'demonstration_only':bool(args.demo),
      'random_feature_selection':'provisional until validation; manual specification',
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists() and not args.overwrite:raise FileExistsError(f'Output exists: {args.output}; use --overwrite if intended')
    args.output.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Converged:',result.converged,'iterations:',result.iterations,flush=True)
    print('Population std:',dict(zip(names,np.round(result.std,4))),flush=True)
    print('Saved:',args.output,flush=True)
    if not result.converged:print('WARNING: NOT CONVERGED. Runner will reject it unless --allow-demo-prior is used.',flush=True)
    return payload


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-responses',type=Path,required=True,help='synthetic_train.csv')
    p.add_argument('--profiles',type=Path,required=True,help='nemotron_mapped.csv')
    p.add_argument('--split-manifest',type=Path,required=True,help='revised uuid_split_manifest.csv')
    p.add_argument('--handoff-dir',type=Path,default=Path(__file__).resolve().parent.parent/'Survey_Team_Handoff')
    p.add_argument('--generator',choices=['mnl','panel_mmnl'],required=True)
    p.add_argument('--train-people',type=int,default=500,help='subsample from 320,666 train UUIDs')
    p.add_argument('--random-features',default='NONE_ASC',help='comma-separated; provisional, tune on Validation')
    p.add_argument('--draws',type=int,default=16)
    p.add_argument('--maxiter',type=int,default=100)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--demo',action='store_true',help='tag output as demo for smoke testing')
    return p.parse_args(argv)


if __name__=='__main__': fit(parse_args())
