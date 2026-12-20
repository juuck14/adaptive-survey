"""Independent human-only simulated marginal-likelihood fit (empirical Bayes).

Fits population *fixed* choice coefficients and a diagonal Normal distribution
for prespecified random-effect columns. This is not a full hierarchical
posterior over hyperparameters, and does not use any response generator model.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from choice_model import FEATURE_NAMES


@dataclass
class FitResult:
    beta: np.ndarray
    std: np.ndarray
    converged: bool
    message: str
    marginal_log_likelihood: float
    iterations: int


def objective_and_gradient(params, X, Z, y, normal_draws, beta_prior_sd=2.5,
                           logstd_prior_center=-0.7, logstd_prior_sd=2.0):
    """Return penalized -log simulated panel likelihood and its analytic gradient.

    X: (N, Q, 4, K); Z: (N, Q, 4, D); y: (N, Q)
    normal_draws: frozen (N, R, D), common random numbers across optimizer steps.
    """
    N, Q, A, K = X.shape
    D = Z.shape[-1]
    beta = params[:K]
    logsd = params[K:]
    assert len(logsd)==D and y.shape==(N,Q)
    std = np.exp(logsd)
    delta = normal_draws * std[None,None,:]
    fixed_u = np.einsum('nqak,k->nqa',X,beta, optimize=True)
    random_u = np.einsum('nqad,nrd->nrqa',Z,delta,optimize=True)
    u = fixed_u[:,None,:,:]+random_u
    logp = u - logsumexp(u,axis=-1,keepdims=True)
    selection = np.broadcast_to(y[:,None,:,None],(N,normal_draws.shape[1],Q,1))
    chosen = np.take_along_axis(logp,selection,axis=-1)[...,0]
    per_draw_ll = chosen.sum(axis=-1)
    norm = logsumexp(per_draw_ll, axis=1, keepdims=True)
    weights = np.exp(per_draw_ll-norm)
    marginal_ll = np.sum(norm[:,0] - np.log(normal_draws.shape[1]))
    residual = np.eye(A)[y][:,None,:,:] - np.exp(logp)
    grad_beta = np.einsum('nr,nrqa,nqak->k',weights,residual,X,optimize=True)
    grad_logstd = np.einsum('nr,nrqa,nqad,nrd->d',weights,residual,Z,delta,optimize=True)
    fixed_penalty = .5*np.sum((beta/beta_prior_sd)**2)
    std_penalty = .5*np.sum(((logsd-logstd_prior_center)/logstd_prior_sd)**2)
    loss = -marginal_ll + fixed_penalty + std_penalty
    gradient = -np.r_[grad_beta,grad_logstd] + np.r_[
        beta/(beta_prior_sd**2),
        (logsd-logstd_prior_center)/(logstd_prior_sd**2),
    ]
    return float(loss),gradient


def fit_population(X, Z, y, *, draws=64, seed=2026, maxiter=180,
                   beta_prior_sd=2.5) -> FitResult:
    if X.ndim!=4 or X.shape[2:]!=(4,len(FEATURE_NAMES)):
        raise ValueError('X must have shape (people,questions,4,features)')
    if Z.shape[:3]!=X.shape[:3] or Z.shape[3]<1:
        raise ValueError('At least one random effect is required, matching X')
    if y.shape != X.shape[:2] or np.any(y<0) or np.any(y>3):
        raise ValueError('Invalid observed choices')
    if draws<4 or maxiter<1:
        raise ValueError('draws>=4 and maxiter>=1 required')
    n=X.shape[0]; D=Z.shape[3]; rng=np.random.default_rng(seed)
    eps=rng.normal(size=(n,draws,D))
    init=np.r_[np.zeros(X.shape[3]),np.full(D,-.7)]
    bounds=[(None,None)]*X.shape[3] + [(-4.5,1.6)]*D
    opt=minimize(objective_and_gradient,init, method='L-BFGS-B',jac=True,
                 args=(X,Z,y,eps,beta_prior_sd),bounds=bounds,
                 options={'maxiter':maxiter, 'ftol':1e-9})
    # Marginal likelihood excludes normal shrinkage terms.
    _,_=objective_and_gradient(opt.x,X,Z,y,eps,beta_prior_sd)
    logp = _marginal_log_likelihood(opt.x,X,Z,y,eps)
    return FitResult(opt.x[:X.shape[3]],np.exp(opt.x[X.shape[3]:]),
                     bool(opt.success),str(opt.message),float(logp),int(opt.nit))


def _marginal_log_likelihood(params,X,Z,y,eps):
    K=X.shape[-1]
    fixed=np.einsum('nqak,k->nqa',X,params[:K],optimize=True)
    delta=eps*np.exp(params[K:])[None,None,:]
    random=np.einsum('nqad,nrd->nrqa',Z,delta,optimize=True)
    logits=fixed[:,None,:,:]+random
    logp=logits-logsumexp(logits,axis=-1,keepdims=True)
    idx=np.broadcast_to(y[:,None,:,None],(*logits.shape[:3],1))
    ll=np.take_along_axis(logp,idx,axis=-1)[...,0].sum(axis=-1)
    return float(np.sum(logsumexp(ll,axis=1)-np.log(eps.shape[1])))
