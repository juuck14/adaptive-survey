"""Stage 4 integration: load the demonstrated human prior and rank real SP tasks."""
import argparse,json
from pathlib import Path
from acquisition import select_next_task
from choice_model import task_context
from load_population_prior import load_human_fitted_prior
from particle_posterior import ParticlePosterior
from test_choice_model import example_person

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--prior',default='outputs/demo_human_prior.json')
a=p.parse_args()

try:
    load_human_fitted_prior(a.prior)
except ValueError as error:
    assert 'Demo fit is not permitted' in str(error)
else:
    raise AssertionError('Demo priors must not silently pass as final research priors')

beta,names,mean,cov=load_human_fitted_prior(a.prior,allow_demo=True)
post=ParticlePosterior.from_gaussian(mean,cov,n_particles=256,seed=42)
tasks=json.loads((Path(__file__).resolve().parent.parent/'Nemotron_Generator_Integration/outputs/sp_tasks.json').read_text())
chosen,eig=select_next_task(post,tasks,example_person(),beta,names,context='transfer')
assert chosen.startswith(('B1_','B2_')) and eig>=0
assert post.n_observed==0  # Acquisition must never reveal an answer.
print(f'PASS: human-only demo prior connects to EIG; first Transfer task={chosen}, EIG={eig:.6f} nats')
print('PASS: demo prior rejected without explicit allow_demo; no hidden responses used')
print('NOTE: this is an integration test, not a held-out performance result')
