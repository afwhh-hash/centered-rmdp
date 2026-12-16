"""Reproducible, serial Garnet Q-error benchmark. Run from this directory."""
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_v]='1'
import sys,ctypes,hashlib,time,platform,random,json,gc
from pathlib import Path
from statistics import median
import numpy as np
from threadpoolctl import threadpool_limits
import clarabel,scipy
from scipy.special import logsumexp
from rmdp.environments import make_garnet
from rmdp.comparison import initial_center
from rmdp.kl import solve_kl_rows
from centered.conic_centered import build_centered_conic
from build import compile_lib
lib=ctypes.CDLL(str(compile_lib()))
P=ctypes.c_void_p
I=ctypes.c_int
D=ctypes.c_double
lib.rows.argtypes=[I,P,P,P,D,P,P,P]
lib.rows.restype=I
def ptr(a):
    assert a.flags['C_CONTIGUOUS'] and a.dtype in (np.int32, np.float64)
    return a.ctypes.data
clock=time.perf_counter
B=6
ALPHA,GAMMA,RADIUS=.5,.9,.05
GRID=[(s,4,.9) for s in (30,100,200,400,800)]+[(s,4,g) for g in (.8,.95,.98,.99,.995) for s in (100,400)]
SEEDS=list(range(12201,12211))
TARGETS=[.01,.001,.0001,.00001]
def model(s,a,seed,g=.9):return make_garnet(s,a,B,seed,g,ALPHA,RADIUS)
def fingerprint(m):
    return hashlib.sha256(m.transition.tobytes()+m.reward.tobytes()).hexdigest()
def emit(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    temp.replace(path)
def sup(q,qr):return float(np.max(np.abs(q-qr)))
class Packed:
    """Pack only supported successors. Positive nominal probabilities are unchanged."""
    def __init__(self,m,engine='native'):
        self.m=m
        self.n=m.reward.size
        self.engine=engine
        assert np.all(m.radius==RADIUS) and np.all(m.prior==1/m.n_actions)
        t=m.transition.reshape(self.n,-1)
        rr,cc=np.nonzero(t)
        self.ix=np.ascontiguousarray(cc.reshape(self.n,B),dtype=np.int32)
        self.p=t[rr,cc].reshape(self.n,B)
        self.p/=self.p.sum(1,keepdims=True)
        self.hint=np.zeros(self.n)
        self.tmp=np.empty(self.n)
        self.ip,self.pp,self.hp,self.tp=map(ptr,(self.ix,self.p,self.hint,self.tmp))
    def inner(self,v,dist=None):
        if self.engine=='project':
            sol=solve_kl_rows(self.p,v[self.ix],RADIUS)
            if dist is not None: dist[:]=sol.probabilities
            return sol.value
        status=lib.rows(self.n,self.ip,self.pp,ptr(v),RADIUS,self.hp,self.tp,
                        None if dist is None else ptr(dist))
        if status:raise RuntimeError('KL root failed at row '+str(status))
        return self.tmp
    def q(self,v,dist=None):
        return self.m.reward + self.m.gamma*self.inner(v,dist).reshape(self.m.reward.shape)
def agg(m,q):
    # Uniform policy prior. In this experiment all values lie in [0,200]
    # before conic recovery, so direct exponentiation in RVI is safe.
    return m.alpha*np.log(np.mean(np.exp(q/m.alpha),axis=1))
def reference(m):
    """Independent 44-bisection KL code. Remove a scalar drift for evaluation only."""
    p=Packed(m,'project')
    v=np.zeros(m.n_states)
    for it in range(1,301):
        q=p.q(v)
        w=m.alpha*logsumexp(np.log(m.prior)+q/m.alpha,axis=1)
        delta=w-v
        v=w+(m.gamma/(1.-m.gamma))*.5*(delta.max()+delta.min())
        if np.ptp(delta)<5e-12:
            q=p.q(v)
            w=m.alpha*logsumexp(np.log(m.prior)+q/m.alpha,axis=1)
            err=sup(p.q(w),q)/(1.-m.gamma)
            if err<2e-9: return v,q,err,it
    raise RuntimeError('reference failed')
def warm(m,tau=.1,engine='native'):
    t=clock()
    p=Packed(m,engine)
    center=initial_center(m)
    for k in range(1,10001):
        q=p.q(center)
        v=agg(m,q)
        cert=sup(center,v)/(1.-m.gamma)
        if cert<=tau*m.alpha:
            elapsed=clock()-t
            return center,v,q,cert,k,elapsed,p
        center=v
    raise RuntimeError('No certified center')
def conic_solve(m,mod,cap,p,tol=1.e-8):
    t=clock()
    st=clarabel.DefaultSettings()
    st.verbose=False
    st.max_threads=1
    st.direct_solve_method='auto'
    st.max_iter=cap
    st.time_limit=300.
    st.tol_gap_abs=st.tol_gap_rel=st.tol_feas=tol
    sol=clarabel.DefaultSolver(mod.P,mod.objective,mod.A,mod.b,mod.cones,st)
    t1=clock()
    result=sol.solve()
    t2=clock()
    x=np.array(result.x[:m.n_states])
    q=None
    if np.isfinite(x).all() and np.all(x>0.):
        v=mod.center+m.alpha*np.log(x)
        p.hint.fill(0.)
        q=p.q(v)
    t3=clock()
    linear=sol.get_info().linsolver
    return dict(backend=linear.name,threads=linear.threads,nnzA=linear.nnzA,nnzL=linear.nnzL,cap=cap,k=result.iterations,status=str(result.status),setup=t1-t,solve=t2-t1,
                recover=t3-t2,raw=t3-t,r_prim=result.r_prim,r_dual=result.r_dual),q
