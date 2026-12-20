"""Stage 6 deterministic tests for multi-effect shape, design and fit support."""
import numpy as np
from choice_model import FEATURE_NAMES
from explore_joint_random_effects import (
    DEFAULT_SPECS, design_rank_diagnostic, parse_specs, parse_seeds,
)
from human_sp_data import load_human_survey, to_design_arrays
from population_fit import fit_population, objective_and_gradient

assert len(DEFAULT_SPECS) == 3
assert [len(x) for x in DEFAULT_SPECS] == [1, 4, 6]
assert parse_specs('NONE_ASC;NONE_ASC,DNS_B,ENG_B') == (
    ('NONE_ASC',), ('NONE_ASC', 'DNS_B', 'ENG_B'))
assert parse_seeds('2026,2027') == [2026, 2027]
for text in ('NONE_ASC,NONE_ASC', 'NONE_ASC;NONE_ASC', 'BAD_NAME'):
    try:parse_specs(text)
    except ValueError:pass
    else:raise AssertionError(f'Invalid model spec accepted: {text}')

survey = load_human_survey()
ids = survey.respondent_ids[:6]
for names in DEFAULT_SPECS:
    X,Z,y = to_design_arrays(survey, ids, names)
    assert X.shape == (6,9,4,len(FEATURE_NAMES))
    assert Z.shape == (6,9,4,len(names))
    rank, cond, correlation = design_rank_diagnostic(Z)
    assert rank > 0 and rank <= len(names)
    assert cond >= 1 or np.isinf(cond)
    assert 0 <= correlation <= 1 + 1e-12
    if len(names) > 1:
        assert rank > 1

# A three-random-effect model must train (at least a few optimizer steps)
# without borrowing any generator coefficients.
names = ('NONE_ASC','DNS_B','ENV_2')
X,Z,y = to_design_arrays(survey, ids, names)
fit = fit_population(X,Z,y,draws=8,maxiter=5,seed=101)
assert fit.beta.shape == (len(FEATURE_NAMES),)
assert fit.std.shape == (len(names),)
assert np.isfinite(fit.beta).all() and (fit.std > 0).all()

# The joint model gradient must also match a numerical finite difference.
from scipy.optimize._numdiff import approx_derivative
rng = np.random.default_rng(29)
X = rng.normal(size=(2,2,4,len(FEATURE_NAMES)))
Z = rng.normal(size=(2,2,4,3))
y = rng.integers(0,4,size=(2,2))
eps = rng.normal(size=(2,9,3))
params = np.r_[rng.normal(scale=.05,size=len(FEATURE_NAMES)),np.log([.3,.6,.9])]
loss,grad = objective_and_gradient(params,X,Z,y,eps)
num = approx_derivative(lambda x:objective_and_gradient(x,X,Z,y,eps)[0],params,method='3-point')
assert np.max(np.abs(grad-num)) < 1e-6

print('PASS: joint 1/4/6 random-effect human SP design matrices and rank checks')
print('PASS: independent 3-effect mixed-logit fit and analytic gradient')
print('PASS: candidate and integration seed validation')
print('NOTE: numerical smoke tests do NOT identify the best random effects or validate predictive ability')
