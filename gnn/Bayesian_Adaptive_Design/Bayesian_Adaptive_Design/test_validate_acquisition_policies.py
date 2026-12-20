"""Toy, reproducible smoke test; DOES NOT use real validation outcomes."""
from __future__ import annotations
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from choice_model import FEATURE_NAMES, PERSON_FIELDS
from synthetic_io import load_tasks, rows_csv


def write_csv(path,fieldnames,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader();w.writerows(rows)


def main():
    root=Path(__file__).resolve().parent.parent
    handoff=root/'Survey_Team_Handoff'
    tasks,by_ctx,initial=load_tasks(handoff)
    with tempfile.TemporaryDirectory() as tempdir:
        temp=Path(tempdir)
        ids=[f'fake-val-{i:02d}' for i in range(9)]
        split=temp/'split.csv'
        write_csv(split,['uuid','split'],[{'uuid':uid,'split':'validation'} for uid in ids]
                  +[{'uuid':'fake-train','split':'train'},{'uuid':'fake-test','split':'test'}])
        profiles=temp/'profiles.csv'
        rows=[]
        for i,uid in enumerate(ids):
            p={f:0 for f in PERSON_FIELDS}
            p['GEN_Z']=i%2;p['GEND_F']=i%2;p['EDU_1']=1
            rows.append({'uuid':uid,**p})
        write_csv(profiles,['uuid',*PERSON_FIELDS],rows)
        bank=temp/'bank.csv'
        fake_choices=[]
        for i,uid in enumerate(ids):
            for ctx in by_ctx:
                for j,tid in enumerate(by_ctx[ctx]):
                    fake_choices.append({'uuid':uid,'task_id':tid,'context':ctx,
                                         'mnl_choice':['A','B','C','NONE'][(j+i)%4],
                                         'mmnl_choice':['A','B','C','NONE'][(j+i+1)%4]})
        write_csv(bank,['uuid','task_id','context','mnl_choice','mmnl_choice'],fake_choices)
        prior=temp/'toy_prior.json'
        prior.write_text(json.dumps({
            'source':'toy_fixture','demonstration_only':True,
            'generator_type':'panel_mmnl','optimizer_converged':True,
            'feature_names':list(FEATURE_NAMES),'fixed_beta':[0.0]*len(FEATURE_NAMES),
            'random_names':['NONE_ASC','DNS_B'],'random_prior_mean':[0.0,0.0],
            'random_prior_covariance':[[1.0,0.0],[0.0,0.2]]
        }),encoding='utf-8')
        script=root/'Bayesian_Adaptive_Design'/'validate_acquisition_policies.py'
        all_paths=[]
        for suffix in ('a','b'):
            out=temp/('out_'+suffix)
            cmd=[sys.executable,str(script),'--validation-responses',str(bank),
                 '--profiles',str(profiles),'--split-manifest',str(split),
                 '--handoff-dir',str(handoff),'--prior',str(prior),
                 '--generator','panel_mmnl','--validation-people','9',
                 '--particles','32','--random-repeats','3','--holdout','6',
                 '--output-dir',str(out),'--allow-demo-prior']
            subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
            path_rows=list(rows_csv(out/'policy_validation_paths.csv'))
            pred_rows=list(rows_csv(out/'policy_validation_predictions.csv'))
            assert len(path_rows)==9*(2+3)*9, len(path_rows)
            assert len(pred_rows)==9*(2+3)*7*6, len(pred_rows)
            grouped={}
            for r in path_rows:
                key=(r['uuid'],r['method'],r['random_repeat'])
                grouped.setdefault(key,[]).append(r)
                assert r['task_id'] not in r['heldout_task_ids'].split('|')
            assert len(grouped)==9*5
            fixed={ctx: [r['task_id'] for r in rows_csv(handoff/'fixed_task_order.csv') if r['context']==ctx] for ctx in by_ctx}
            for (uid,method,rep),vals in grouped.items():
                assert len(vals)==9
                ctx=vals[0]['context']
                if method=='fixed':assert [x['task_id'] for x in vals]==fixed[ctx]
                assert [x['task_id'] for x in vals[:3]]==initial[ctx]
            summ=json.loads((out/'policy_validation_summary.json').read_text())
            assert len(summ['results_by_method_budget'])==3*7
            assert summ['adaptive_candidates_at_budget_3']==9
            all_paths.append((out/'policy_validation_paths.csv').read_bytes())
        assert all_paths[0]==all_paths[1], 'Not deterministic at fixed seed'
    print('PASS: 9 toy Validation people x 3 methods (3 random rollouts), 3+6 questions, 6 true cross-block holdouts, paired scoring, reproducible. NO REAL DATA USED.')


if __name__=='__main__':main()
