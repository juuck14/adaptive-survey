"""VALIDATION-ONLY paired acquisition audit: EIG / Random / original-block Fixed.

Every method has the same Gaussian prior, particle draw, initial 3 responses,
response-bank outcomes, and person-specific held-out opposite-block tasks.

Critical scope limitation: to preserve the team's EXACT Fixed 6 questions, six
holdout questions are taken from the *other* nine-question block, and excluded
from adaptive candidates. Thus adaptive policies have 9 eligible candidates
at budget 3 (not the final survey's 15). This measures cross-block prediction,
not the full production policy or downstream coefficient recovery.

Only revealed choices are passed to any policy. Holdout choices are read only
by the scoring function, never by selection or posterior updates.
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

from acquisition import select_next_task
from choice_model import ALTERNATIVES
from particle_posterior import ParticlePosterior
from synthetic_io import (BASE_BLOCK, CONTEXTS, ResponseOracle, load_tasks,
                          load_train_profiles, read_prior, read_selected_responses,
                          read_uuid_split, rows_csv, stable_seed, read_uuid_cohort,
                          choice_column_for_generator)


def read_fixed_order(handoff_dir: Path, tasks, contexts, initial):
    entries = defaultdict(list)
    for row in rows_csv(handoff_dir / 'fixed_task_order.csv'):
        ctx = row['context']
        if ctx not in CONTEXTS:
            raise ValueError(f'Unknown Fixed context {ctx}')
        entries[ctx].append((int(row['question_order']), row['task_id']))
    fixed = {}
    for ctx in CONTEXTS:
        order = [tid for _, tid in sorted(entries[ctx])]
        expected_numbers = sorted(i for i, _ in entries[ctx])
        if expected_numbers != list(range(1, 10)) or len(order) != 9 or len(set(order)) != 9:
            raise ValueError(f'Fixed order does not contain exactly 9 unique positions: {ctx}')
        if order[:3] != initial[ctx]:
            raise ValueError(f'Fixed first 3 disagree with common initial tasks: {ctx}')
        if any(tid not in contexts[ctx] or tasks[tid]['block'] != BASE_BLOCK[ctx] for tid in order):
            raise ValueError(f'Fixed order includes a task outside the base block: {ctx}')
        fixed[ctx] = order
    return fixed


def logloss_accuracy(p, actual):
    p = np.asarray(p, dtype=float)
    if p.shape != (4,) or not np.all(np.isfinite(p)) or np.any(p < -1e-12) or not np.isclose(p.sum(), 1, atol=1e-9):
        raise ValueError('Invalid predictive probability vector')
    idx = ALTERNATIVES.index(actual)
    return -math.log(max(float(p[idx]), 1e-15)), int(int(p.argmax()) == idx)


def save_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='raise')
        w.writeheader()
        w.writerows(rows)


def summarize(predictions, n_people, *, contexts_only=False):
    """Mean over respondents, NOT over 3 random rollouts as if independent."""
    per_person = defaultdict(list)
    for r in predictions:
        key = (r['context'] if contexts_only else 'overall', r['method'], int(r['budget']), r['uuid'])
        per_person[key].append(r)
    per_group = defaultdict(list)
    for (ctx, method, budget, uid), rows in per_person.items():
        # Six holdouts * repetitions (if random). Average within respondent.
        per_group[(ctx, method, budget)].append({
            'uuid': uid,
            'nll': float(np.mean([r['nll'] for r in rows])),
            'acc': float(np.mean([r['correct'] for r in rows])),
            'ess': float(np.mean([r['ess'] for r in rows])),
        })
    summaries = []
    for (ctx, method, budget), people in sorted(per_group.items()):
        summaries.append({'context':ctx, 'method':method, 'budget':budget,
                          'respondents':len(people),
                          'mean_nll':float(np.mean([p['nll'] for p in people])),
                          'accuracy':float(np.mean([p['acc'] for p in people])),
                          'mean_ess':float(np.mean([p['ess'] for p in people]))})
    return summaries, per_group


def paired_summary(per_group, seed, *, bootstrap_samples=1000):
    result = {}
    for other in ('fixed','random'):
        eig = {p['uuid']:p for p in per_group[('overall','eig',9)]}
        comparison = {p['uuid']:p for p in per_group[('overall',other,9)]}
        assert len(eig)==len(comparison) and set(eig)==set(comparison)
        ids = sorted(eig)
        # Positive means EIG is better than the comparator.
        nll_adv = np.array([comparison[i]['nll'] - eig[i]['nll'] for i in ids])
        acc_adv = np.array([eig[i]['acc'] - comparison[i]['acc'] for i in ids])
        rng = np.random.default_rng(stable_seed(seed,'bootstrap|'+other))
        indices = rng.integers(0,len(ids),size=(bootstrap_samples,len(ids)))
        def metric(values):
            bs = values[indices].mean(axis=1)
            return {'EIG_advantage':float(values.mean()),
                    'bootstrap_95pct_interval':[float(x) for x in np.quantile(bs,[.025,.975])]}
        result['eig_vs_'+other] = {
            'n_people':len(ids),
            'nll_lower_is_better': metric(nll_adv),
            'accuracy_higher_is_better': metric(acc_adv),
        }
    return result


def run(args):
    if not 9 <= args.validation_people or not 1 <= args.holdout <= 9 or args.particles < 2 or args.random_repeats < 1:
        raise ValueError('Require >=9 Validation people, holdout 1..9, particles >=2, random repeats >=1')
    handoff = args.handoff_dir
    tasks, context_ids, initial = load_tasks(handoff)
    fixed = read_fixed_order(handoff, tasks, context_ids, initial)
    manifest = read_uuid_split(args.split_manifest)
    val_ids = [uid for uid, label in manifest.items() if label == 'validation']
    if args.validation_people > len(val_ids):
        raise ValueError('Requested more people than Validation split contains')
    rng = random.Random(args.seed)
    if args.validation_uuid_file:
        selected=read_uuid_cohort(args.validation_uuid_file,manifest,'validation')
        if len(selected)!=args.validation_people:
            raise ValueError(f'Validation cohort has {len(selected)} people, expected {args.validation_people}')
    else:
        selected = sorted(rng.sample(val_ids, args.validation_people))
    assignments = selected[:]
    rng.shuffle(assignments)
    context_of = {uid: CONTEXTS[i % 3] for i, uid in enumerate(assignments)}
    if any(manifest[uid] != 'validation' for uid in selected):
        raise AssertionError('Data leakage: selected non-Validation UUID')

    obj,beta,names,mu,cov = read_prior(args.prior,args.generator,allow_demo=args.allow_demo_prior)
    if obj.get('source')!='synthetic_train' and not args.allow_demo_prior:
        raise ValueError('Expected prior fitted on Synthetic Train')
    prior_hash = obj.get('split_manifest_sha256')
    if prior_hash and hashlib.sha256(args.split_manifest.read_bytes()).hexdigest() != prior_hash:
        raise ValueError('Prior and validation runner use different split manifests')

    # Holdouts are exclusively in the opposite block: ensures the original
    # nine-question Fixed design remains an eligible sequence, without any
    # holdout reveal. This is a deliberately narrower validation estimand.
    holdouts = {}
    candidates = {}
    for uid in selected:
        ctx = context_of[uid]
        other_block = sorted(t for t in context_ids[ctx] if tasks[t]['block'] != BASE_BLOCK[ctx])
        assert len(other_block) == 9
        holdouts[uid] = sorted(random.Random(stable_seed(args.seed,'cross-block-holdout|'+uid))
                               .sample(other_block,args.holdout))
        candidates[uid] = sorted(set(context_ids[ctx]) - set(initial[ctx]) - set(holdouts[uid]))
        if len(candidates[uid]) < 6:
            raise ValueError('Fewer than six eligible adaptive tasks')
        if any(t in holdouts[uid] for t in fixed[ctx]):
            raise AssertionError('Holdout overlaps original Fixed order')

    profiles = load_train_profiles(args.profiles,selected)
    needed = {uid:set(context_ids[context_of[uid]]) for uid in selected}
    choice_col = choice_column_for_generator(args.generator)
    print(f'Streaming {len(selected)} VALIDATION respondents; {args.holdout} cross-block holdouts/person...',flush=True)
    bank = read_selected_responses(args.validation_responses,context_of,needed,choice_column=choice_col)
    output = args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    prediction_path=output/'policy_validation_predictions.csv'
    path_path=output/'policy_validation_paths.csv'
    comparisons_path=output/'policy_validation_comparison.csv'
    summary_path=output/'policy_validation_summary.json'
    targets=[prediction_path,path_path,comparisons_path,summary_path]
    if any(x.exists() for x in targets) and not args.overwrite:
        raise FileExistsError('Output exists: choose a fresh --output-dir or use --overwrite')
    predictions=[];paths=[]
    policies = [('eig',1),('fixed',1),('random',args.random_repeats)]
    for i,uid in enumerate(selected,1):
        ctx=context_of[uid];person=profiles[uid]
        heldout=holdouts[uid]
        for method,n_repeats in policies:
            for replicate in range(1,n_repeats+1):
                # IDENTICAL particles and initial 3 answers across all policies.
                posterior=ParticlePosterior.from_gaussian(mu,cov,n_particles=args.particles,
                                                        seed=stable_seed(args.seed,uid))
                oracle=ResponseOracle(bank[uid]); asked=[]
                rseed=stable_seed(args.seed,f'random-policy|{uid}|{replicate}')
                chooser = random.Random(rseed)

                def reveal(tid,order,score=''):
                    if tid in asked or tid in heldout:
                        raise AssertionError('Attempted to reveal duplicate or heldout choice')
                    answer=oracle.reveal(tid)
                    posterior.observe(tasks[tid],person,beta,names,answer)
                    asked.append(tid)
                    paths.append({'uuid':uid,'context':ctx,'method':method,'random_repeat':replicate,
                                  'question_order':order,'task_id':tid,'choice':answer,
                                  'eig_score_at_selection':score,'ess_after':posterior.effective_sample_size,
                                  'heldout_task_ids':'|'.join(heldout)})

                def score_current(budget):
                    # Holdout answers used ONLY here after observing selected tasks;
                    # they are never revealed to the posterior or acquisition.
                    for tid in heldout:
                        pred=posterior.predictive_probabilities(tasks[tid],person,beta,names)
                        nll,correct=logloss_accuracy(pred, bank[uid][tid])
                        predictions.append({'uuid':uid,'context':ctx,'method':method,
                                            'random_repeat':replicate,'budget':budget,
                                            'heldout_task_id':tid,'nll':nll,'correct':correct,
                                            'ess':posterior.effective_sample_size})

                for order,tid in enumerate(initial[ctx],1):
                    reveal(tid,order)
                score_current(3)
                for order in range(4,10):
                    if method == 'fixed':
                        tid=fixed[ctx][order-1]; score=''
                    elif method == 'random':
                        available=sorted(set(candidates[uid])-set(asked))
                        tid=chooser.choice(available); score=''
                    else:
                        tid,value=select_next_task(posterior,(tasks[t] for t in context_ids[ctx]),
                                                   person,beta,names,asked_task_ids=asked,
                                                   heldout_task_ids=heldout,context=ctx)
                        score=f'{value:.14g}'
                    if tid not in candidates[uid]:
                        raise AssertionError(f'Policy proposed disallowed candidate {tid}')
                    reveal(tid,order,score)
                    score_current(order)
                if len(asked)!=9 or len(set(asked))!=9 or oracle.revealed!=set(asked):
                    raise AssertionError('Invalid 3+6 question trajectory')
                if method=='fixed' and asked!=fixed[ctx]:
                    raise AssertionError('Fixed deviated from team order')
        if i % 50 == 0:
            print(f'Validated {i}/{len(selected)} respondents...',flush=True)

    pred_fields=['uuid','context','method','random_repeat','budget','heldout_task_id','nll','correct','ess']
    path_fields=['uuid','context','method','random_repeat','question_order','task_id','choice','eig_score_at_selection','ess_after','heldout_task_ids']
    save_csv(prediction_path,pred_fields,predictions)
    save_csv(path_path,path_fields,paths)
    overall, per_group = summarize(predictions,len(selected))
    by_ctx,_=summarize(predictions,len(selected),contexts_only=True)
    save_csv(comparisons_path,['context','method','budget','respondents','mean_nll','accuracy','mean_ess'], overall+by_ctx)
    paired=paired_summary(per_group,args.seed)
    summary={
        'status':'VALIDATION_ONLY_not_final_team_test',
        'evaluation_type':'cross-block heldout choice prediction',
        'scope_warning':('Heldouts are sampled only from the other 9-question block to preserve '
                         'exact Fixed order. They are excluded from Adaptive candidates. '
                         'This is NOT the full final 15-candidate acquisition experiment.'),
        'cohort_rule':'Random Validation UUID sample, balanced contexts; same people and holdouts across policies',
        'generator':args.generator,'prior_file':str(args.prior),
        'prior_sha256':hashlib.sha256(args.prior.read_bytes()).hexdigest(),
        'split_manifest_sha256':hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        'selected_validation_ids_sha256':hashlib.sha256('\n'.join(selected).encode()).hexdigest(),
        'seed':args.seed,'people':len(selected),'particles':args.particles,
        'random_repeats':args.random_repeats,'holdout_per_person':args.holdout,
        'initial_questions':3,'adaptive_questions':6,
        'adaptive_candidates_at_budget_3':15-args.holdout,
        'fixed_order':'Survey_Team_Handoff/fixed_task_order.csv (unchanged)',
        'results_by_method_budget':overall,'results_by_context_method_budget':by_ctx,
        'paired_eig_advantage_at_budget_9':paired,
    }
    summary_path.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'VALIDATION ONLY: {len(selected)} people; {args.holdout} shared other-block holdout questions/person',flush=True)
    print('Method      Q=3 NLL   Q=9 NLL  Q=9 Accuracy  Final mean ESS',flush=True)
    for method in ['eig','random','fixed']:
        a=next(x for x in overall if x['method']==method and x['budget']==3)
        b=next(x for x in overall if x['method']==method and x['budget']==9)
        print(f'{method:<10} {a["mean_nll"]:.5f}   {b["mean_nll"]:.5f}   {b["accuracy"]:.4f}        {b["mean_ess"]:.1f}',flush=True)
    for key,detail in paired.items():
        d=detail['nll_lower_is_better']
        print(f'{key} NLL improvement (positive favors EIG): {d["EIG_advantage"]:.6f}, '
              f'95% respondent-bootstrap CI {d["bootstrap_95pct_interval"]}',flush=True)
    print('Saved:',output,flush=True)
    return summary


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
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
    p.add_argument('--random-repeats',type=int,default=3)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--allow-demo-prior',action='store_true',help='Toy tests ONLY; not valid research results')
    p.add_argument('--overwrite',action='store_true')
    return p.parse_args(argv)


if __name__=='__main__':
    run(parse_args())
