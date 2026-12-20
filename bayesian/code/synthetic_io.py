"""Strict data adapters for the team's Nov 12 survey handoff.

Response bank is used as a choice-revelation oracle only; acquisition never
reads unrevealed answers. CSV reading is streamed so 21M-row files fit RAM.
"""
from __future__ import annotations
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from choice_model import ALTERNATIVES, ATTRIBUTES, CONTEXT_BY_BLOCK, PERSON_FIELDS, build_fixed_matrix

CONTEXTS = ('transfer', 'layover', 'stopover')
GENERATOR_CHOICE_COLUMNS = {
    'mnl': 'mnl_choice',
    'panel_mmnl': 'mmnl_choice',
    'gaussian_mixture': 'gaussian_mixture_choice',
}


def choice_column_for_generator(generator):
    try:
        return GENERATOR_CHOICE_COLUMNS[generator]
    except KeyError:
        raise ValueError(f'Unknown generator type: {generator!r}') from None


def read_uuid_cohort(path, splits, expected_split):
    """Read a single-column or multi-column CSV with a `uuid` header.

    Every listed respondent MUST belong to the specified manifest split.
    """
    ids=[]; seen=set()
    for row in rows_csv(path):
        if 'uuid' not in row:
            raise ValueError(f'UUID cohort file must have a uuid column: {path}')
        uid=row['uuid'].strip()
        if not uid or uid in seen:
            raise ValueError(f'Blank or duplicate UUID in cohort: {uid!r}')
        if splits.get(uid)!=expected_split:
            raise ValueError(f'UUID {uid} not assigned to {expected_split} by split manifest')
        ids.append(uid)
        seen.add(uid)
    if not ids: raise ValueError('Empty UUID cohort file')
    return sorted(ids)

BASE_BLOCK = {'transfer':1,'layover':3,'stopover':5}
SAMPLE_COLUMNS = ('sample_id','uuid','context','stratum_id','generation','gender','education',
                  'replicate_id','sampling_seed') + PERSON_FIELDS


def rows_csv(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames):
            raise ValueError(f'Invalid or duplicate CSV header: {path}')
        for row in reader:
            yield row


def read_uuid_split(path):
    out={}
    for row in rows_csv(path):
        uid=row['uuid'].strip(); s=row['split'].strip()
        if not uid or uid in out or s not in {'train','validation','test'}:
            raise ValueError(f'Invalid UUID split manifest entry: {uid!r} {s!r}')
        out[uid]=s
    if not out: raise ValueError('Empty split manifest')
    return out


def load_tasks(handoff_dir):
    by_id=defaultdict(list)
    for r in rows_csv(Path(handoff_dir)/'task_catalog.csv'):
        by_id[r['task_id']].append(r)
    if len(by_id)!=54: raise ValueError(f'Expected 54 tasks, got {len(by_id)}')
    tasks={}; context_ids=defaultdict(list)
    for tid,records in by_id.items():
        if [r['alternative'] for r in records] != list(ALTERNATIVES):
            raise ValueError(f'Invalid alternative order for {tid}')
        first=records[0]; block=int(first['task_block']); ctx=first['context']
        if CONTEXT_BY_BLOCK[block]!=ctx:raise ValueError(f'Task context mismatch: {tid}')
        alts=[{f:int(r[f]) for f in ATTRIBUTES} if r['alternative']!='NONE' else {} for r in records]
        task={'task_id':tid,'block':block,'cset':int(first['question_in_block']),
              'time_code':first['time_code'],'alternatives':alts}
        build_fixed_matrix(task,{f:0 for f in PERSON_FIELDS})
        tasks[tid]=task; context_ids[ctx].append(tid)
    if any(len(context_ids[ctx])!=18 for ctx in CONTEXTS):raise ValueError('Expected 18 tasks/context')
    initial=defaultdict(list)
    for row in rows_csv(Path(handoff_dir)/'initial_tasks_main.csv'):
        initial[row['context']].append((int(row['initial_position']),row['task_id']))
    for ctx in CONTEXTS:
        initial[ctx]=[tid for _,tid in sorted(initial[ctx])]
        if len(initial[ctx])!=3 or len(set(initial[ctx]))!=3:
            raise ValueError(f'Expected three initial tasks for {ctx}')
        if any(tid not in context_ids[ctx] for tid in initial[ctx]):raise ValueError('Initial context mismatch')
    return tasks,dict(context_ids),dict(initial)


def load_samples(path, *, limit=None, split_manifest=None):
    samples=[]; seen=set()
    for row in rows_csv(path):
        if any(k not in row for k in SAMPLE_COLUMNS):raise ValueError('Sample file is missing required columns')
        uid=row['uuid']; ctx=row['context']
        if not uid or uid in seen or ctx not in CONTEXTS:raise ValueError('Invalid/duplicate sample UUID or context')
        seen.add(uid)
        if split_manifest is not None and split_manifest.get(uid)!='test':
            raise ValueError(f'Evaluation UUID is not in Test: {uid}')
        p={name:int(row[name]) for name in PERSON_FIELDS}
        if any(v not in (0,1) for v in p.values()):raise ValueError('Invalid 0/1 demographic fields')
        samples.append(row)
        if limit and len(samples)>=limit:break
    if not samples:raise ValueError('No sample respondents')
    if len({row['replicate_id'] for row in samples})!=1:raise ValueError('Mixed replicate IDs in one sample file')
    rep=int(samples[0]['replicate_id'])
    if not (1<=rep<=10):raise ValueError('Replicate must be 1..10')
    if any(int(row['sampling_seed'])!=20261110+rep for row in samples):
        raise ValueError('Invalid sampling seed for replicate')
    return samples


def load_train_profiles(path, requested_uuids):
    wanted=set(requested_uuids); profiles={}
    for row in rows_csv(path):
        uid=row['uuid']
        if uid in wanted:
            if uid in profiles:raise ValueError(f'Duplicate profile UUID {uid}')
            profiles[uid]={k:int(row[k]) for k in PERSON_FIELDS}
    if len(profiles)!=len(wanted):
        raise ValueError(f'Missing {len(wanted)-len(profiles)} requested train profiles')
    return profiles


def read_selected_responses(path, requested_by_uuid, required_task_ids_by_uuid, *, choice_column):
    """Scan the response CSV once; keep only allowed UUID/task pairs.

    Selection policy receives only the explicit reveal(task_id) interface, not
    this mapping. The entire mapping is loaded for oracle simulation only.
    """
    if choice_column not in GENERATOR_CHOICE_COLUMNS.values():raise ValueError('Unknown choice column')
    requested=set(requested_by_uuid); answers=defaultdict(dict)
    count=0
    for row in rows_csv(path):
        uid=row['uuid']
        if uid not in requested:continue
        tid=row['task_id']
        if tid not in required_task_ids_by_uuid[uid]:continue
        if row['context']!=requested_by_uuid[uid]:
            raise ValueError(f'Unexpected context in response bank: {uid} {tid}')
        answer=row[choice_column]
        if answer not in ALTERNATIVES:raise ValueError(f'Invalid choice: {uid} {tid} {answer!r}')
        if tid in answers[uid]:raise ValueError(f'Duplicate respondent-task answer: {uid} {tid}')
        answers[uid][tid]=answer
        count+=1
    expected=sum(len(s) for s in required_task_ids_by_uuid.values())
    if count!=expected:
        missing=[(uid,sorted(set(required_task_ids_by_uuid[uid])-answers[uid].keys())[:4])
                 for uid in requested if len(answers[uid])!=len(required_task_ids_by_uuid[uid])]
        raise ValueError(f'Response bank incomplete: got {count} expected {expected}; examples {missing[:5]}')
    return answers


class ResponseOracle:
    """Only expose the requested answer, never other candidate outcomes."""
    def __init__(self, answer_by_task):
        self._answers=dict(answer_by_task)
        self.revealed=set()
    def reveal(self, task_id):
        if task_id in self.revealed:raise ValueError(f'Task already revealed: {task_id}')
        self.revealed.add(task_id)
        return self._answers[task_id]


def stable_seed(base, key):
    payload=f'{int(base)}|{key}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')


def read_prior(path, generator_type, *, allow_demo=False):
    from choice_model import FEATURE_NAMES,RANDOM_FEATURE_CANDIDATES
    import numpy as np
    obj=json.loads(Path(path).read_text(encoding='utf-8'))
    if obj.get('source')!='synthetic_train' and not allow_demo:
        raise ValueError('Prior must be fitted on Synthetic Train, not Human or Generator coefficients')
    if obj.get('generator_type')!=generator_type:raise ValueError('Prior generator_type mismatch')
    if obj.get('demonstration_only') and not allow_demo:raise ValueError('Toy/demo prior cannot be used for final study')
    if not obj.get('optimizer_converged') and not allow_demo:
        raise ValueError('Prior optimizer did not converge; do not use for final study')
    if obj.get('feature_names')!=list(FEATURE_NAMES):raise ValueError('Feature list/order mismatch')
    names=tuple(obj['random_names'])
    if not names or len(set(names))!=len(names) or any(n not in RANDOM_FEATURE_CANDIDATES for n in names):
        raise ValueError('Invalid random effect specification')
    beta=np.asarray(obj['fixed_beta'],dtype=float)
    mu=np.asarray(obj['random_prior_mean'],dtype=float)
    cov=np.asarray(obj['random_prior_covariance'],dtype=float)
    if beta.shape!=(len(FEATURE_NAMES),) or mu.shape!=(len(names),) or cov.shape!=(len(names),len(names)):
        raise ValueError('Bad prior dimensions')
    if not np.isfinite(beta).all() or not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError('Non-finite prior')
    if not np.allclose(cov,cov.T) or np.linalg.eigvalsh(cov).min()<=0:
        raise ValueError('Non-positive-definite covariance')
    return obj,beta,names,mu,cov
