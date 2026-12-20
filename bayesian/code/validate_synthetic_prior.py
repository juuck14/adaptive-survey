"""Stage 7.1: VALIDATION-only evaluation of Synthetic-Train Bayesian prior.

For each held-out VALIDATION respondent:
  1. Assign one of 3 travel contexts, independent of that person's responses.
  2. Reveal 3 prespecified initial questions to update the particle posterior.
  3. Predict 6 unrevealed, deterministic heldout context questions, without
     updating posterior on those answers.
  4. Report prior-only vs after-initial-3 log-loss and accuracy.

This is a diagnostic for choosing prior/model settings, not the team's final
population coefficient recovery evaluation. NO TEST RESPONSES are read.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from choice_model import ALTERNATIVES
from particle_posterior import ParticlePosterior
from synthetic_io import (CONTEXTS, load_tasks, load_train_profiles,
                          read_prior, read_selected_responses,
                          read_uuid_split, stable_seed, read_uuid_cohort,
                          choice_column_for_generator)


def _score(p, choice):
    probs = np.asarray(p, dtype=float)
    if probs.shape != (4,) or not np.isfinite(probs).all() or probs.min() < -1e-10:
        raise ValueError('Invalid four-alternative probability vector')
    j=ALTERNATIVES.index(choice)
    return -math.log(max(float(probs[j]), 1e-15)), int(int(probs.argmax()) == j)


def evaluate(args):
    if args.validation_people < 3 or args.particles < 2 or not 1 <= args.holdout <= 15:
        raise ValueError('Require >=3 validation people, >=2 particles, 1..15 holdout questions')
    splits=read_uuid_split(args.split_manifest)
    validation_ids=[uid for uid, label in splits.items() if label == 'validation']
    if args.validation_people > len(validation_ids):
        raise ValueError('Requested too many validation respondents')
    rng=random.Random(args.seed)
    if args.validation_uuid_file:
        selected=read_uuid_cohort(args.validation_uuid_file,splits,'validation')
        if len(selected)!=args.validation_people:
            raise ValueError(f'Validation UUID cohort has {len(selected)} people; --validation-people={args.validation_people}')
    else:
        selected=sorted(rng.sample(validation_ids,args.validation_people))
    assignments=selected[:]
    rng.shuffle(assignments)
    context_of={uid:CONTEXTS[i%3] for i,uid in enumerate(assignments)}
    tasks,context_ids,initial=load_tasks(args.handoff_dir)
    # Choose holdouts from the 15 non-initial tasks using a stable seed. Neither
    # the model nor the question selection ever sees the heldout responses.
    holdouts={}
    for uid in selected:
        ctx=context_of[uid]
        remaining=sorted(set(context_ids[ctx])-set(initial[ctx]))
        local_rng=random.Random(stable_seed(args.seed,f'val-holdout|{uid}'))
        holdouts[uid]=sorted(local_rng.sample(remaining,args.holdout))
    required={uid:set(initial[context_of[uid]])|set(holdouts[uid]) for uid in selected}
    profiles=load_train_profiles(args.profiles,selected)
    obj,beta,names,mu,cov=read_prior(args.prior,args.generator,allow_demo=args.allow_demo_prior)
    if obj.get('source')!='synthetic_train' and not args.allow_demo_prior:
        raise ValueError('Only synthetic_train priors can be used')
    if args.prior.exists() and obj.get('split_manifest_sha256') and (hashlib.sha256(args.split_manifest.read_bytes()).hexdigest()!=obj['split_manifest_sha256']):
        raise ValueError('Prior was fitted with a different split manifest')
    choice_col=choice_column_for_generator(args.generator)
    print(f'Reading {len(selected)} VALIDATION respondents (streaming)...',flush=True)
    bank=read_selected_responses(args.validation_responses,context_of,required,choice_column=choice_col)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    details_path=args.output_dir/'validation_predictions.csv'
    summary_path=args.output_dir/'validation_summary.json'
    if not args.overwrite and (details_path.exists() or summary_path.exists()):
        raise FileExistsError('Validation output exists; use a new output folder or --overwrite')
    rows=[]
    by_ctx=defaultdict(list)
    for i,uid in enumerate(selected,1):
        ctx=context_of[uid]; person=profiles[uid]
        posterior=ParticlePosterior.from_gaussian(mu,cov,n_particles=args.particles,
                                                 seed=stable_seed(args.seed,uid))
        # Evaluate prior-only probabilities on EXACTLY the same particles for
        # a fair paired before/after comparison.
        baseline={tid:posterior.predictive_probabilities(tasks[tid],person,beta,names)
                  for tid in holdouts[uid]}
        for tid in initial[ctx]:
            posterior.observe(tasks[tid],person,beta,names,bank[uid][tid])
        for tid in holdouts[uid]:
            observed=bank[uid][tid]
            p_after=posterior.predictive_probabilities(tasks[tid],person,beta,names)
            nll_before,acc_before=_score(baseline[tid],observed)
            nll_after,acc_after=_score(p_after,observed)
            row={'uuid':uid,'context':ctx,'task_id':tid,'actual_choice':observed,
                 'nll_prior':nll_before,'nll_after_3':nll_after,
                 'correct_prior':acc_before,'correct_after_3':acc_after,
                 'ess_after_3':posterior.effective_sample_size}
            rows.append(row);by_ctx[ctx].append(row)
        if i%100==0:print(f'Validated {i}/{len(selected)} respondents...',flush=True)
    fields=['uuid','context','task_id','actual_choice','nll_prior','nll_after_3',
            'correct_prior','correct_after_3','ess_after_3']
    with details_path.open('w',newline='',encoding='utf-8-sig') as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    def summarize(rs):
        return {'questions':len(rs),'mean_nll_prior':float(np.mean([r['nll_prior'] for r in rs])),
                'mean_nll_after_3':float(np.mean([r['nll_after_3'] for r in rs])),
                'accuracy_prior':float(np.mean([r['correct_prior'] for r in rs])),
                'accuracy_after_3':float(np.mean([r['correct_after_3'] for r in rs])),
                'mean_ess_after_3':float(np.mean([r['ess_after_3'] for r in rs]))}
    summary={'status':'validation_only_not_final_test',
             'prior_file':args.prior.name,'prior_sha256':hashlib.sha256(args.prior.read_bytes()).hexdigest(),
             'generator':args.generator,'random_names':list(names),'seed':args.seed,
             'validation_people':len(selected),'holdout_questions_per_person':args.holdout,
             'initial_questions_per_person':3,'particles':args.particles,
             'split_manifest_sha256':hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
             'validation_uuid_sha256':hashlib.sha256('\n'.join(selected).encode()).hexdigest(),
             'holdout_rule':'deterministically sample from 15 non-initial questions in the assigned context; never update on heldout answers',
             'overall':summarize(rows),
             'by_context':{ctx:summarize(by_ctx[ctx]) for ctx in CONTEXTS}}
    summary_path.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    s=summary['overall']
    print(f'VALIDATION ONLY: people={len(selected)}, heldout choice tasks={len(rows)}',flush=True)
    print(f'NLL prior={s["mean_nll_prior"]:.5f}, NLL after 3={s["mean_nll_after_3"]:.5f} (lower better)',flush=True)
    print(f'Accuracy prior={s["accuracy_prior"]:.4f}, Accuracy after 3={s["accuracy_after_3"]:.4f} (higher better)',flush=True)
    print('Saved:',summary_path,'and',details_path,flush=True)
    return summary


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-responses',required=True,type=Path)
    p.add_argument('--profiles',required=True,type=Path)
    p.add_argument('--split-manifest',required=True,type=Path)
    p.add_argument('--prior',required=True,type=Path)
    p.add_argument('--generator',required=True,choices=['mnl','panel_mmnl','gaussian_mixture'])
    p.add_argument('--validation-uuid-file',type=Path,help='Exact shared Validation cohort CSV with uuid column')
    p.add_argument('--handoff-dir',type=Path,default=Path(__file__).resolve().parent.parent/'Survey_Team_Handoff')
    p.add_argument('--validation-people',type=int,default=300)
    p.add_argument('--holdout',type=int,default=6)
    p.add_argument('--particles',type=int,default=512)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--allow-demo-prior',action='store_true',help='Only for synthetic fixture tests')
    p.add_argument('--overwrite',action='store_true')
    return p.parse_args(argv)

if __name__=='__main__':
    evaluate(parse_args())
