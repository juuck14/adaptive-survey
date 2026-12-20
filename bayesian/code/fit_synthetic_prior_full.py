"""Memory-bounded empirical-Bayes simulated panel MMNL fitting on Synthetic TRAIN.

Separate opt-in runner; never overwrites legacy Stage-7 training or Test results.
Scans train responses once, stores only compact int8 choices, precomputes design
features by demographics, then evaluates *full-batch* L-BFGS-B objective in
small respondent chunks. All individuals share a single random-effects vector
across the chosen 9, 18, or 54 panel tasks. This is NOT a hierarchical Bayes
hyperparameter posterior, and reading extra Train tasks changes the training
information budget (report it when comparing with other learners).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from choice_model import (
    ALTERNATIVES, CONTEXT_BY_BLOCK, FEATURE_NAMES, PERSON_FIELDS,
    RANDOM_FEATURE_CANDIDATES, build_fixed_matrix, build_random_matrix,
)
from population_fit import objective_and_gradient
from synthetic_io import (
    CONTEXTS, load_tasks, load_train_profiles, read_uuid_split, rows_csv,
    read_uuid_cohort, choice_column_for_generator,
)

CHOICE_TO_INT = {alt: i for i, alt in enumerate(ALTERNATIVES)}


def _question_indices(tasks, mode):
    ids = sorted(tasks, key=lambda t: (int(tasks[t]['block']), int(tasks[t]['cset'])))
    if mode == 'all54':
        return ids, np.arange(54, dtype=np.uint8), None
    if mode == 'one_context18':
        by_ctx = [[j for j, tid in enumerate(ids)
                   if CONTEXT_BY_BLOCK[int(tasks[tid]['block'])] == c]
                  for c in CONTEXTS]
        assert all(len(z) == 18 for z in by_ctx)
        return ids, None, np.asarray(by_ctx, dtype=np.uint8)
    if mode == 'one_block9':
        by_block = [[j for j, tid in enumerate(ids) if int(tasks[tid]['block']) == b]
                    for b in (1,3,5)]
        assert all(len(z) == 9 for z in by_block)
        return ids, None, np.asarray(by_block, dtype=np.uint8)
    raise ValueError('Unknown question mode')


def _selection(splits, people, seed, train_uuid_file=None):
    train = [uid for uid, label in splits.items() if label == 'train']
    if not train:
        raise ValueError('No Train UUIDs')
    rng = random.Random(seed)
    if train_uuid_file is not None:
        selected = read_uuid_cohort(train_uuid_file, splits, 'train')
        if people not in (0,len(selected)):
            raise ValueError(f'--train-people must be 0 or exact cohort size {len(selected)} when --train-uuid-file is provided')
    elif people == 0:
        selected = sorted(train)
    else:
        if people < 10 or people > len(train):
            raise ValueError(f'--train-people must be 0 (all) or 10..{len(train)}')
        selected = sorted(rng.sample(train, people))
    shuffled = selected[:]
    rng.shuffle(shuffled)
    assignment = {uid: i % 3 for i, uid in enumerate(shuffled)}
    return selected, assignment


class CompactPanelData:
    def __init__(self, *, train_file, profiles_file, split_file, handoff_dir,
                 generator, train_people, question_mode, random_names, seed, train_uuid_file=None):
        self.generator = generator
        self.names = tuple(random_names)
        self.question_mode = question_mode
        self.split_path = Path(split_file)
        splits = read_uuid_split(split_file)
        self.uuids, assignments = _selection(splits, train_people, seed, train_uuid_file)
        self.n = len(self.uuids)
        tasks, _, _ = load_tasks(handoff_dir)
        task_ids, all_questions, per_assignment = _question_indices(tasks, question_mode)
        self.task_ids = tuple(task_ids)
        self.index_by_uuid = {uid: i for i, uid in enumerate(self.uuids)}
        self.task_index = {tid: i for i, tid in enumerate(task_ids)}
        self.questions = np.empty((self.n, len(all_questions) if all_questions is not None
                                   else per_assignment.shape[1]), dtype=np.uint8)
        for i, uid in enumerate(self.uuids):
            self.questions[i, :] = (all_questions if all_questions is not None
                                    else per_assignment[assignments[uid]])
        self.q = self.questions.shape[1]

        print(f'Reading {self.n:,} requested Train profiles...', flush=True)
        profiles = load_train_profiles(profiles_file, self.uuids)
        types = {}
        self.type_index = np.empty(self.n, dtype=np.uint8)
        type_persons = []
        for i, uid in enumerate(self.uuids):
            person = profiles[uid]
            key = tuple(person[f] for f in PERSON_FIELDS)
            if key not in types:
                types[key] = len(type_persons)
                type_persons.append(person)
            self.type_index[i] = types[key]
        del profiles
        print(f'Precomputing design matrices for {len(type_persons)} profile types...', flush=True)
        self.X_lookup = np.asarray([[build_fixed_matrix(tasks[tid], p) for tid in task_ids]
                                    for p in type_persons], dtype=np.float64)
        self.Z_lookup = np.asarray([[build_random_matrix(tasks[tid], p, self.names)
                                     for tid in task_ids] for p in type_persons], dtype=np.float64)
        self.K = len(FEATURE_NAMES)
        self.D = len(self.names)
        self.choices = np.full((self.n, 54), 255, dtype=np.uint8)
        column = choice_column_for_generator(generator)
        count = 0
        print('Scanning the Synthetic TRAIN response file once...', flush=True)
        for row in rows_csv(train_file):
            uid = row['uuid']
            if splits.get(uid) != 'train':
                if generator == 'gaussian_mixture':
                    # The new bank is a single all-population file. Never train
                    # on a Validation/Test UUID, even though their rows exist.
                    continue
                raise ValueError(f'Non-Train UUID present in Train response CSV: {uid}')
            i = self.index_by_uuid.get(uid)
            if i is None:
                continue
            tid = row['task_id']
            j = self.task_index.get(tid)
            if j is None:
                raise ValueError(f'Unknown task_id: {tid}')
            if row['context'] != CONTEXT_BY_BLOCK[int(tasks[tid]['block'])]:
                raise ValueError(f'Context mismatch: {uid}, {tid}')
            ans = CHOICE_TO_INT.get(row[column])
            if ans is None:
                raise ValueError(f'Invalid answer: {uid}, {tid}')
            if self.choices[i,j] != 255:
                raise ValueError(f'Duplicate response: {uid}, {tid}')
            self.choices[i,j] = ans
            count += 1
        expected = self.n * 54
        if count != expected or np.any(self.choices == 255):
            raise ValueError(f'Incomplete Train response bank: observed {count:,}, expected {expected:,}')
        self.training_id_sha256 = hashlib.sha256('\n'.join(self.uuids).encode()).hexdigest()
        self.split_sha256 = hashlib.sha256(Path(split_file).read_bytes()).hexdigest()
        self.train_responses_file = Path(train_file).name
        print(f'Loaded {count:,} Train responses; using {self.n:,} people × {self.q} tasks '
              f'= {self.n * self.q:,} training choices.', flush=True)

    def batches(self, batch_size, seed, draws):
        """Yield stable CRNs for identical objective/gradient across optimizer calls."""
        rng = np.random.default_rng(seed)
        for start in range(0, self.n, batch_size):
            stop = min(start + batch_size, self.n)
            typ = self.type_index[start:stop, None]
            indices = self.questions[start:stop]
            X = self.X_lookup[typ, indices]
            Z = self.Z_lookup[typ, indices]
            y = self.choices[np.arange(start, stop)[:,None], indices].astype(np.int64)
            eps = rng.standard_normal((stop-start, draws, self.D))
            yield X, Z, y, eps


def full_objective(params, data, *, batch_size, seed, draws, verbose=False):
    # The likelihood is accumulated over complete respondents (panel units).
    # Normal penalties are applied ONCE, not once per batch.
    loss = 0.0
    grad = np.zeros_like(params, dtype=np.float64)
    for X,Z,y,eps in data.batches(batch_size,seed,draws):
        f,g = objective_and_gradient(params,X,Z,y,eps,
                                     beta_prior_sd=np.inf, logstd_prior_sd=np.inf)
        loss += f
        grad += g
    beta=params[:data.K]
    logsd=params[data.K:]
    loss += 0.5 * np.sum((beta/2.5)**2) + 0.5 * np.sum(((logsd+0.7)/2.0)**2)
    grad[:data.K] += beta/(2.5**2)
    grad[data.K:] += (logsd+0.7)/(2.0**2)
    # Average for numerically well-scaled L-BFGS-B as n grows. Same optimum.
    return float(loss/data.n), grad/data.n


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-responses',type=Path,required=True)
    p.add_argument('--profiles',type=Path,required=True)
    p.add_argument('--split-manifest',type=Path,required=True)
    p.add_argument('--handoff-dir',type=Path,
                   default=Path(__file__).resolve().parent.parent/'Survey_Team_Handoff')
    p.add_argument('--generator',choices=('mnl','panel_mmnl','gaussian_mixture'),required=True)
    p.add_argument('--train-uuid-file',type=Path,help='Exact shared Train cohort CSV with uuid column; overrides random selection')
    p.add_argument('--train-people',type=int,default=0,help='0: all Train UUIDs (default)')
    p.add_argument('--question-mode',choices=('one_block9','one_context18','all54'),
                   default='all54')
    p.add_argument('--random-features',default='NONE_ASC,DNS_B,ENG_B,ENV_2')
    p.add_argument('--draws',type=int,default=64)
    p.add_argument('--maxiter',type=int,default=150)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--init-prior',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--demo',action='store_true')
    args=p.parse_args(argv)
    if args.draws < 4 or args.maxiter < 1 or args.batch_size < 1:
        p.error('draws >= 4, maxiter >= 1, batch-size >= 1 required')
    names=tuple(x.strip() for x in args.random_features.split(',') if x.strip())
    if not names or len(names) != len(set(names)) or any(x not in RANDOM_FEATURE_CANDIDATES for x in names):
        p.error('Invalid --random-features')
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f'Output already exists: {args.output}')
    data=CompactPanelData(train_file=args.train_responses,profiles_file=args.profiles,
                          split_file=args.split_manifest,handoff_dir=args.handoff_dir,
                          generator=args.generator,train_people=args.train_people,
                          question_mode=args.question_mode,random_names=names,seed=args.seed,
                          train_uuid_file=args.train_uuid_file)
    init=np.r_[np.zeros(data.K),np.full(data.D,-0.7)]
    if args.init_prior is not None:
        from synthetic_io import read_prior
        obj,beta,prior_names,_,cov=read_prior(args.init_prior,args.generator)
        if tuple(prior_names)!=names:
            raise ValueError('Warm-start prior must have identical random effect names and order')
        if obj.get('split_manifest_sha256')!=data.split_sha256:
            raise ValueError('Warm-start prior split manifest mismatch')
        init=np.r_[beta,np.log(np.sqrt(np.diag(cov)))]
    calls=0
    def fun(params):
        nonlocal calls
        calls+=1
        value, grad=full_objective(params,data,batch_size=args.batch_size,
                                   seed=args.seed,draws=args.draws)
        if calls == 1 or calls % 5 == 0:
            print(f'Objective evaluation {calls}, mean penalized NLL={value:.6f}',flush=True)
        return value,grad
    bounds=[(None,None)]*data.K + [(-4.5,1.6)]*data.D
    print(f'Fitting {args.generator}: {data.n:,} Train people, {data.q} tasks/person, '
          f'{args.draws} draws, {args.batch_size} people/batch...',flush=True)
    fit=minimize(fun,init,method='L-BFGS-B',jac=True,bounds=bounds,
                 options={'maxiter':args.maxiter,'ftol':1e-9})
    beta=fit.x[:data.K]
    std=np.exp(fit.x[data.K:])
    penalty=0.5*np.sum((beta/2.5)**2)+0.5*np.sum(((fit.x[data.K:]+0.7)/2.0)**2)
    result={
        'source':'synthetic_train',
        'model_type':'empirical_bayes_simulated_panel_mixed_logit',
        'not_full_hierarchical_posterior':True,
        'generator_coefficients_used':False,
        'hidden_generator_tastes_used':False,
        'generator_type':args.generator,
        'feature_names':list(FEATURE_NAMES),
        'fixed_beta':beta.tolist(),
        'random_names':list(names),
        'random_prior_mean':[0.0]*data.D,
        'random_prior_covariance':np.diag(std**2).tolist(),
        'population_random_std':std.tolist(),
        'n_train_people':data.n,
        'n_train_choice_tasks':data.n*data.q,
        'training_id_sha256':data.training_id_sha256,
        'train_uuid_file':args.train_uuid_file.name if args.train_uuid_file else None,
        'train_responses_file':data.train_responses_file,
        'split_manifest_sha256':data.split_sha256,
        'training_question_rule':f'{args.question_mode}, all chosen Train responses',
        'seed':args.seed,
        'integration_draws':args.draws,
        'optimization_maxiter':args.maxiter,
        'training_batch_size':args.batch_size,
        'train_objective':'mean penalized simulated panel negative log-likelihood',
        'optimizer_converged':bool(fit.success),
        'optimizer_iterations':int(fit.nit),
        'optimizer_message':str(fit.message),
        'train_simulated_marginal_log_likelihood':float(-fit.fun*data.n+penalty),
        'demonstration_only':bool(args.demo),
        'random_feature_selection':'manual setting; finalize from Validation only',
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f'Output already exists: {args.output}')
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Converged:',fit.success,'iterations:',fit.nit,flush=True)
    print('Random-effect std:',dict(zip(names,np.round(std,4))),flush=True)
    print('Saved:',args.output,flush=True)
    if not fit.success:
        print('WARNING: not converged; do not use prior for final survey.',flush=True)
    return result

if __name__=='__main__':
    main()
