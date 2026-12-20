"""Numeric and real-schema tests for independent human-population fitting."""
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from choice_model import FEATURE_NAMES
from human_sp_data import load_human_survey, to_design_arrays
from population_fit import objective_and_gradient,fit_population

rng=np.random.default_rng(11)
X=rng.normal(size=(3,2,4,len(FEATURE_NAMES)))
Z=rng.normal(size=(3,2,4,2))
y=rng.integers(0,4,size=(3,2))
eps=rng.normal(size=(3,10,2))
theta=np.r_[rng.normal(scale=.1,size=len(FEATURE_NAMES)),np.log([.5,.9])]
loss,grad=objective_and_gradient(theta,X,Z,y,eps)
num=approx_derivative(lambda x:objective_and_gradient(x,X,Z,y,eps)[0],theta,method='3-point')
assert np.max(abs(grad-num))<1e-6, np.max(abs(grad-num))
print('PASS: analytic marginal-likelihood gradient matches finite differences')

s=load_human_survey()
assert len(s.respondent_ids)==621 and len(set(s.respondent_ids))==621
assert all(len(t)==9 for t in s.tasks)
assert all(len(a)==9 and set(a).issubset({0,1,2,3}) for a in s.answers)
assert len(set((t['block'],t['cset']) for ts in s.tasks for t in ts))==54
print('PASS: human Excel 621 respondents, 5,589 choice tasks, 54 design tasks')

ids=[v for i,v in enumerate(s.respondent_ids) if i%11==0]
X,Z,y=to_design_arrays(s,ids,('NONE_ASC',))
assert X.shape==(len(ids),9,4,len(FEATURE_NAMES))
assert Z.shape==(len(ids),9,4,1)
assert y.shape==(len(ids),9)
fit=fit_population(X[:8],Z[:8],y[:8],draws=8,maxiter=6,seed=9)
assert np.isfinite(fit.beta).all() and np.isfinite(fit.std).all() and (fit.std>0).all()
print('PASS: independent population fitting produces finite coefficients and prior std')
print('NOTE: short optimization is a smoke test only; fit convergence/validation not established')
