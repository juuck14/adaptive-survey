"""Optional synthetic-only regression tests: no private responder data required."""
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from choice_model import FEATURE_NAMES
from population_fit import objective_and_gradient
from fit_synthetic_prior_full import full_objective

class Toy:
    def __init__(self):
        self.K=len(FEATURE_NAMES)
        self.D=4
        self.n=5
        self.rng=np.random.default_rng(51)
        self.X=self.rng.normal(size=(self.n,4,4,self.K))*.2
        self.Z=self.rng.normal(size=(self.n,4,4,self.D))*.2
        self.y=self.rng.integers(0,4,size=(self.n,4))
    def batches(self, batch_size, seed, draws):
        r=np.random.default_rng(seed)
        for a in range(0,self.n,batch_size):
            b=min(self.n,a+batch_size)
            yield self.X[a:b],self.Z[a:b],self.y[a:b],r.normal(size=(b-a,draws,self.D))

if __name__=='__main__':
    t=Toy()
    p=np.r_[np.full(t.K,.02),np.log([.4,.6,.7,.9])]
    fs, gs=full_objective(p,t,batch_size=2,seed=2026,draws=8)
    eps=np.concatenate([e for _,_,_,e in t.batches(2,2026,8)])
    fo,go=objective_and_gradient(p,t.X,t.Z,t.y,eps)
    assert abs(fs-fo/t.n)<1e-10
    assert max(abs(gs-go/t.n))<1e-10
    g_fd=approx_derivative(lambda x:full_objective(x,t,batch_size=2,seed=2026,draws=8)[0],p,method='3-point')
    assert max(abs(gs-g_fd))<1e-7
    print('PASS: batched and monolithic panel likelihood/gradient exactly match; finite differences pass')
