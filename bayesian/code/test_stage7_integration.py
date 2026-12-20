"""End-to-end FORMAT smoke test with made-up responses, NEVER study data."""
from __future__ import annotations
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from choice_model import FEATURE_NAMES
from synthetic_io import load_tasks, rows_csv


def main():
    root=Path(__file__).resolve().parent.parent
    # Construct three fictitious records from the public schema.
    stratum=json.loads((root/'Survey_Team_Handoff/package_manifest.json').read_text())['profile_strata'][0]
    persons=[dict(sample_id=f'{ctx}_0001', uuid=f'fake-{ctx}', context=ctx,
                  replicate_id='1', sampling_seed='20261111',
                  **{k:v for k,v in stratum.items() if k!='quota_per_context'})
             for ctx in ('transfer','layover','stopover')]
    tasks,contexts,_=load_tasks(root/'Survey_Team_Handoff')
    with tempfile.TemporaryDirectory(prefix='bayesian_stage7_demo_') as tmp:
        temp=Path(tmp)
        split_path=temp/'split.csv'
        split_path.write_text('uuid,split\n'+''.join(r['uuid']+',test\n' for r in persons))
        bank=temp/'FAKE_TEST_BANK.csv'
        with bank.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['uuid','context','task_id','block','time_code','mnl_choice','mmnl_choice']);w.writeheader()
            for s in persons:
                for tid in contexts[s['context']]:
                    task=tasks[tid]
                    h=int(hashlib.sha256(f'{s["uuid"]}|{tid}'.encode()).hexdigest(),16)
                    w.writerow({'uuid':s['uuid'],'context':s['context'],'task_id':tid,
                                'block':task['block'],'time_code':task['time_code'],
                                'mnl_choice':['A','B','C','NONE'][h%4],
                                'mmnl_choice':['A','B','C','NONE'][(h//4)%4]})
        # The runner --limit 3 reads the first three rows. Create a mini sample
        # with one respondent per context for proper coverage.
        mini=temp/'sampled_respondents_rep01.csv'
        fields=list(persons[0])
        with mini.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(persons)
        for generator in ('mnl','panel_mmnl'):
            prior=temp/f'FAKE_DEMO_PRIOR_{generator}.json'
            prior.write_text(json.dumps({'source':'toy_fixture','demonstration_only':True,
                'generator_type':generator,'optimizer_converged':True,'feature_names':list(FEATURE_NAMES),
                'fixed_beta':[0.0]*len(FEATURE_NAMES),'random_names':['NONE_ASC'],
                'random_prior_mean':[0.0],'random_prior_covariance':[[0.8]]}))
            subprocess.run([sys.executable,str(root/'code'/'run_synthetic_bayesian.py'),
                            '--sample',str(mini),'--test-responses',str(bank),
                            '--split-manifest',str(split_path),'--prior',str(prior),
                            '--generator',generator,'--particles','32','--limit','3',
                            '--allow-demo-prior','--output-dir',str(temp/'out')],check=True)
            csvpath=temp/'out'/f'PILOT_ONLY_responses_rep01_{generator}_bayesian.csv'
            with csvpath.open('r',encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            assert len(rows)==27
            assert {row['context'] for row in rows}=={'transfer','layover','stopover'}
            assert all(int(row['question_order']) in range(1,10) for row in rows)
            assert all(row['phase']==('initial' if int(row['question_order'])<=3 else 'subsequent') for row in rows)
    print('PASS: Stage-7 MNL + MMNL toy demo, all 3 contexts, 3 people x 9 tasks. NO REAL RESPONSE DATA USED.')

if __name__=='__main__': main()
