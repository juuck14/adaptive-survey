"""Read a human-only empirical-Bayes prior for the existing Stage 2/3 model."""
import json
from pathlib import Path
import numpy as np
from choice_model import FEATURE_NAMES, RANDOM_FEATURE_CANDIDATES


def load_human_fitted_prior(path, *, allow_demo=False, require_converged=True):
    info=json.loads(Path(path).read_text(encoding='utf-8'))
    if info.get('generator_coefficients_used') is not False:
        raise ValueError('Prior provenance is not human-only')
    if info.get('demonstration_only') and not allow_demo:
        raise ValueError('Demo fit is not permitted as a research prior (allow_demo=True for toy test)')
    if require_converged and not info.get('optimizer_converged'):
        raise ValueError('Optimizer did not converge; improve fit before use')
    if info.get('feature_names')!=list(FEATURE_NAMES):
        raise ValueError('Feature names/order do not match the current SP choice model')
    names=tuple(info['random_names'])
    if not names or len(set(names))!=len(names) or any(v not in RANDOM_FEATURE_CANDIDATES for v in names):
        raise ValueError('Invalid random effect names')
    beta=np.asarray(info['fixed_beta'],dtype=float)
    mu=np.asarray(info['random_prior_mean'],dtype=float)
    cov=np.asarray(info['random_prior_covariance'],dtype=float)
    if (beta.shape!=(len(FEATURE_NAMES),) or mu.shape!=(len(names),)
        or cov.shape!=(len(names),len(names))):
        raise ValueError('Invalid prior dimensions')
    if not np.isfinite(beta).all() or not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError('Nonfinite prior values')
    if not np.allclose(cov,cov.T) or np.linalg.eigvalsh(cov).min()<=0:
        raise ValueError('Invalid random effect covariance')
    return beta,names,mu,cov
