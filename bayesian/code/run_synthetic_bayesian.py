"""Run Stage-6 Bayesian EIG adaptive surveys using Nov-12 team handoff.

Exactly 3 common initial tasks, then 6 sequential EIG-selected tasks
from the 15 remaining tasks in the assigned context. Every response is
revealed by UUID/task from a fixed synthetic response bank; no outcomes are
passed into selection. Writes the original team's 32-column survey CSV.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from acquisition import select_next_task
from choice_model import PERSON_FIELDS, ALTERNATIVES
from particle_posterior import ParticlePosterior
from synthetic_io import (BASE_BLOCK, ResponseOracle, load_samples, load_tasks,
                          read_prior, read_selected_responses, read_uuid_split, stable_seed,
                          choice_column_for_generator)

SAMPLE_FIELDS=('sample_id','uuid','context','stratum_id','generation','gender','education',
               'replicate_id','sampling_seed')+PERSON_FIELDS
EXTRA_FIELDS=('schema_version','run_id','generator_type','selection_method',
              'survey_instance_id','base_block','task_id','task_block',
              'question_in_block','question_order','phase','chosen_alternative',
              'acquisition_score','selection_time_ms')
FIELDS=SAMPLE_FIELDS+EXTRA_FIELDS


def write_manifest(path,source,run_id,rep,gen,sample_path,prior,seed,respondents,rows,started,done,
                   package, *, pilot=False):
    with (package/'run_manifest_template.csv').open('r',encoding='utf-8-sig',newline='') as template:
        manifest_fields=next(csv.reader(template))
    info={
      'schema_version':'1.0.0','run_id':run_id,'replicate_id':rep,
      'generator_type':gen,'selection_method':'bayesian',
      'sample_file':sample_path.name,'sampling_seed':20261110+rep,
      'task_catalog_version':'sp54_corrected_20261112','initial_set_version':'initial3_n500_20261112',
      'generator_version':'', # not documented in the fixed response bank
      'policy_version':f'Stage6_EIG_particles{seed[1]}_{prior.get("training_id_sha256", "demo")[:12]}',
      'policy_seed':seed[0], 'response_source':str(source),
      'response_bank_version':('panel_gaussian_mixture_refit' if gen=='gaussian_mixture' else
                               'existing_synthetic_responses_full'), 'response_seed':'',
      'run_status':'PILOT_ONLY' if pilot else 'completed',
      'expected_respondents':respondents,'completed_respondents':respondents,
      'response_rows':rows,'started_at':started,'completed_at':done,'error_message':''
    }
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=manifest_fields);w.writeheader();w.writerow(info)


def run(args):
    if args.particles<2:raise ValueError('--particles must be at least 2')
    handoff=args.handoff_dir
    tasks,context_ids,initial=load_tasks(handoff)
    split=read_uuid_split(args.split_manifest)
    seed_file = getattr(args, "particle_seeds", None)
    seeds = json.loads(seed_file.read_text(encoding="utf-8")) if seed_file else None
    if seeds is not None and (args.seed != 2026 or set(seeds) != {u for u in split if split[u] == "test"}):
        raise ValueError("The replay seeds must cover exactly the seed-2026 evaluation cohort")
    samples=load_samples(args.sample,limit=args.limit,split_manifest=split)
    rep=int(samples[0]['replicate_id']); gen=args.generator
    prior_obj,beta,names,mu,cov=read_prior(args.prior,gen,allow_demo=args.allow_demo_prior)
    prior_split_hash=prior_obj.get('split_manifest_sha256')
    if prior_split_hash and hashlib.sha256(args.split_manifest.read_bytes()).hexdigest()!=prior_split_hash:
        raise ValueError('Fitted prior and Test runner use different split manifests')
    if not args.limit and (args.allow_demo_prior or prior_obj.get('demonstration_only')):
        raise ValueError('Demo prior is only allowed with --limit (pilot); never for full results')
    if not args.limit and len(samples)!=1500:
        raise ValueError(f'Official rep must have exactly 1,500 people, got {len(samples)}')
    if not args.limit and Counter(r['context'] for r in samples)!={'transfer':500,'layover':500,'stopover':500}:
        raise ValueError('Official rep must have exactly 500 people in each context')
    requested={r['uuid']:r['context'] for r in samples}
    wanted={uid:set(context_ids[context]) for uid,context in requested.items()}
    choice_col=choice_column_for_generator(gen)
    print(f'Reading {len(samples)} selected Test respondents from response bank (streaming)...',flush=True)
    bank=read_selected_responses(args.test_responses,requested,wanted,choice_column=choice_col)
    suffix=f'rep{rep:02d}_{gen}_bayesian'
    pilot_prefix='PILOT_ONLY_' if args.limit else ''
    args.output_dir.mkdir(parents=True,exist_ok=True)
    output=args.output_dir/f'{pilot_prefix}responses_{suffix}.csv'
    manifest=args.output_dir/f'{pilot_prefix}run_manifest_{suffix}.csv'
    diagnostics=args.output_dir/f'{pilot_prefix}diagnostics_{suffix}.csv'
    if not args.overwrite and any(f.exists() for f in (output,manifest,diagnostics)):
        raise FileExistsError('Output exists; use a fresh --output-dir or explicitly add --overwrite')
    temp=output.with_name(output.name+'.partial')
    if temp.exists(): raise FileExistsError(f'Previous partial run exists: {temp}')
    started=time.strftime('%Y-%m-%dT%H:%M:%S%z')
    diag=[];nrows=0
    try:
        with temp.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader()
            for i,sample in enumerate(samples,1):
                uid=sample['uuid'];ctx=sample['context'];person={k:int(sample[k]) for k in PERSON_FIELDS}
                posterior=ParticlePosterior.from_gaussian(mu,cov,n_particles=args.particles,
                                                           seed=seeds[uid] if seeds is not None else stable_seed(args.seed,uid))
                oracle=ResponseOracle(bank[uid])
                asked=[];run_id=suffix
                instance=f'{run_id}__{sample["sample_id"]}'
                common={key:sample[key] for key in SAMPLE_FIELDS}
                common.update({'schema_version':'1.0.0','run_id':run_id,'generator_type':gen,
                               'selection_method':'bayesian','survey_instance_id':instance,
                               'base_block':BASE_BLOCK[ctx]})
                def emit(tid,order,phase,score='',elapsed=''):
                    nonlocal nrows
                    task=tasks[tid]
                    # Crucial: the oracle reveals ONLY the chosen task's response.
                    answer=oracle.reveal(tid)
                    posterior.observe(task,person,beta,names,answer)
                    asked.append(tid)
                    row={**common,'task_id':tid,'task_block':task['block'],
                         'question_in_block':task['cset'],'question_order':order,
                         'phase':phase,'chosen_alternative':answer,
                         'acquisition_score':score,'selection_time_ms':elapsed}
                    writer.writerow(row);nrows+=1
                for j,tid in enumerate(initial[ctx],1):emit(tid,j,'initial')
                for order in range(4,10):
                    t0=time.perf_counter()
                    tid,score=select_next_task(posterior,(tasks[t] for t in context_ids[ctx]),
                                               person,beta,names,asked_task_ids=asked,
                                               context=ctx)
                    elapsed_ms=(time.perf_counter()-t0)*1000
                    if not math.isfinite(score) or score<0:raise ValueError(f'Invalid EIG: {score}')
                    emit(tid,order,'subsequent',f'{score:.12g}',f'{elapsed_ms:.4f}')
                if len(asked)!=9 or len(set(asked))!=9 or oracle.revealed!=set(asked):
                    raise AssertionError('Invalid survey question sequence')
                diag.append({'sample_id':sample['sample_id'],'uuid':uid,'context':ctx,
                             'final_effective_sample_size':posterior.effective_sample_size,
                             'n_observed':posterior.n_observed})
                if i%100==0: print(f'Completed {i}/{len(samples)} surveys...',flush=True)
        if nrows!=len(samples)*9:raise AssertionError('Incorrect response row count')
        temp.replace(output)
    except Exception:
        print(f'Run failed; partial file preserved at {temp}',file=sys.stderr)
        raise
    with diagnostics.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['sample_id','uuid','context','final_effective_sample_size','n_observed'])
        w.writeheader();w.writerows(diag)
    completed=time.strftime('%Y-%m-%dT%H:%M:%S%z')
    write_manifest(manifest,args.test_responses,suffix,rep,gen,args.sample,prior_obj,(args.seed,args.particles),
                   len(samples),nrows,started,completed,handoff,pilot=bool(args.limit))
    print(f'Written {nrows} rows: {output}',flush=True)
    print(f'Final particle ESS: min={min(d["final_effective_sample_size"] for d in diag):.1f}; '
          f'median={sorted(d["final_effective_sample_size"] for d in diag)[len(diag)//2]:.1f} '
          f'out of {args.particles}',flush=True)
    if not args.skip_team_validation:
        if gen=='gaussian_mixture':
            # The supplied official Nov-12 validator only allows mnl and
            # panel_mmnl. Run a strict LOCAL extension until team updates it.
            cmd=[sys.executable,str(Path(__file__).with_name('validate_gaussian_team_schema.py')),
                 str(output),'--handoff-dir',str(handoff),
                 '--expect-respondents',str(len(samples))]
        else:
            cmd=[sys.executable,str(handoff/'validate_and_convert.py'),str(output),
                 '--expect-respondents',str(len(samples))]
        if not args.limit:cmd.extend(['--expect-per-context','500'])
        print(('Running LOCAL Gaussian extension of team validator (not official approval)...'
               if gen=='gaussian_mixture' else 'Running official team CSV validator...'),flush=True)
        subprocess.run(cmd,check=True)
    print(('Gaussian run passed local schema checks; team must approve Gaussian generator_type before final estimator.'
           if gen=='gaussian_mixture' else
           'Validated the response CSV and saved the run manifest.'),flush=True)
    return output


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sample',type=Path,required=True,help='sampled_respondents_repXX.csv')
    p.add_argument('--test-responses',type=Path,required=True,help='synthetic_test.csv')
    p.add_argument('--split-manifest',type=Path,required=True,help='revised uuid_split_manifest.csv')
    p.add_argument('--prior',type=Path,required=True,help='generator-matched, fitted Synthetic Train prior JSON')
    p.add_argument('--generator',choices=['mnl','panel_mmnl','gaussian_mixture'],required=True)
    p.add_argument('--handoff-dir',type=Path,default=Path(__file__).resolve().parent.parent/'Survey_Team_Handoff')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--particle-seeds',type=Path,help="Indexed seed-2026 particle streams for the public study")
    p.add_argument('--particles',type=int,default=1024)
    p.add_argument('--limit',type=int,default=None,help='PILOT ONLY: test with first N sample respondents')
    p.add_argument('--allow-demo-prior',action='store_true',help='PILOT ONLY: accept toy/nonconverged prior')
    p.add_argument('--skip-team-validation',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    return p.parse_args(argv)


if __name__=='__main__':run(parse_args())
