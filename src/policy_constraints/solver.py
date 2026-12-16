"""Explicit (y,q,x,mu,lambda,tau,eta) saddle algorithm and recentering.

The local policy solve constructs reset multipliers and diagnostics only.
Neither it nor reference value iteration replaces the x block in training.
Finite boxes and step sizes are numerical choices, not convergence claims.
"""
from dataclasses import dataclass
import time
import numpy as np
from rmdp.kl import solve_kl_rows
from rmdp.followup_refinement import _entropy_logs


NAMES = ('y','q','x','mu','lam','tau','eta')


@dataclass
class Point:
    y: np.ndarray
    q: np.ndarray
    x: np.ndarray
    mu: np.ndarray
    lam: np.ndarray
    tau: np.ndarray
    eta: np.ndarray

    def blocks(self):
        return tuple(getattr(self,n) for n in NAMES)

    def copy(self):
        return Point(*(a.copy() for a in self.blocks()))

    def mixed(self, other, fraction):
        return Point(*(a*(1-fraction)+b*fraction for a,b in zip(self.blocks(),other.blocks())))

    def extrapolate(self, previous):
        return Point(*(2*a-b for a,b in zip(self.blocks(),previous.blocks())))

    def as_dict(self):
        return {n:a.tolist() for n,a in zip(NAMES,self.blocks())}

    @classmethod
    def from_dict(cls,data):
        return cls(*(np.asarray(data[n],dtype=float) for n in NAMES))


def recenter(center, z, alpha, theta=1.):
    if not 0 < theta <= 1:
        raise ValueError('Invalid recentering fraction')
    shift = theta*alpha*np.log(z.y)
    scale = np.exp(-shift/alpha)
    out = z.copy()
    out.y *= scale; out.q *= scale[:,None]; out.x *= scale[:,None]
    return center+shift,out


class Oracle:
    def __init__(self, mdp, policies, center, c=None):
        self.mdp,self.policies = mdp,policies
        self.center = np.asarray(center,dtype=float).copy()
        self.c = np.ones(mdp.n_states)/mdp.n_states if c is None else np.asarray(c,dtype=float)
        self.envelope_calls = self.operator_calls = self.auxiliary_solves = self.linear_solves = 0

    def envelope(self,y):
        self.envelope_calls += 1
        mdp = self.mdp
        v = self.center+mdp.alpha*np.log(y)
        inner = solve_kl_rows(mdp.transition.reshape(-1,mdp.n_states),v,mdp.radius.ravel())
        logm = (mdp.reward-self.center[:,None]+mdp.gamma*inner.value.reshape(mdp.reward.shape))/mdp.alpha
        if not np.all(np.isfinite(logm)) or np.max(np.abs(logm)) > 650:
            raise FloatingPointError('Unsafe robust envelope scale')
        m = np.exp(logm)
        J = mdp.gamma*m.ravel()[:,None]*inner.probabilities/y[None,:]
        return m,J,inner.probabilities.reshape(mdp.transition.shape)

    def local(self,logq):
        self.auxiliary_solves += 1
        return self.policies.solve(np.log(self.mdp.prior)+logq)

    def operator(self,z):
        self.operator_calls += 1
        m,J,P = self.envelope(z.y)
        B,b = self.policies.B,self.policies.b
        lr = np.log(z.x)-np.log(self.mdp.prior)-np.log(z.q)
        R = np.sum(z.x*lr,axis=1)
        f = Point(-self.c+z.mu-J.T@z.lam.ravel()-np.sum(b*z.eta,axis=1),
                  z.lam-z.tau[:,None]*z.x/z.q,
                  -z.mu[:,None]+z.tau[:,None]*(lr+1)+np.einsum('ska,sk->sa',B,z.eta),
                  z.x.sum(axis=1)-z.y,m-z.q,-R,
                  b*z.y[:,None]-np.einsum('ska,sa->sk',B,z.x))
        if not all(np.all(np.isfinite(a)) for a in f.blocks()):
            raise FloatingPointError('Nonfinite saddle operator')
        return f,m,P

    def flow_reset(self,z,P=None,damping=1.):
        if P is None:
            _,_,P = self.envelope(z.y)
        local = self.local(np.log(z.q))
        transition = np.einsum('sa,saj->sj',local.policy,P)
        self.linear_solves += 1
        omega = np.linalg.solve(np.eye(self.mdp.n_states)-self.mdp.gamma*transition.T,self.c*z.y)
        tau = omega/z.y
        target = Point(z.y.copy(),z.q.copy(),z.x.copy(),
                       tau*(1+np.sum(self.policies.b*local.xi,axis=1)),
                       omega[:,None]*local.policy/z.q,tau,tau[:,None]*local.xi)
        return z.mixed(target,damping)

    def quality(self,z,m=None):
        if m is None:
            m,_,_ = self.envelope(z.y)
        g = self.local(np.log(m))
        alpha,gamma = self.mdp.alpha,self.mdp.gamma
        center_cert = float(alpha*np.max(np.abs(g.log_g-np.log(z.y)))/(1-gamma))
        q_defect = float(alpha*np.max(np.abs(np.log(z.q)-np.log(m))))
        norm = float(np.max(np.abs(z.x.sum(axis=1)/z.y-1)))
        entropy = np.sum(z.x*(np.log(z.x)-np.log(self.mdp.prior)-np.log(z.q)),axis=1)/z.y
        pol = np.einsum('ska,sa->sk',self.policies.B,z.x)/z.y[:,None]-self.policies.b
        pi = z.x/z.x.sum(axis=1,keepdims=True)
        out = {'center_certificate':center_cert,'q_defect':q_defect,
               'q_error_upper_bound':q_defect+gamma*center_cert,
               'normalization_relative_residual':norm,
               'robust_inequality_value_violation':float(max(0,alpha*np.max(np.log(z.q)-np.log(m)))),
               'entropy_scaled_violation':float(max(0,np.max(entropy))),
               'policy_lift_scaled_violation':float(max(0,np.max(pol))) if pol.size else 0.,
               'raw_policy_violation':self.policies.violation(pi)}
        out['selection_merit'] = (out['q_error_upper_bound']+alpha*(norm+out['entropy_scaled_violation']+out['policy_lift_scaled_violation']+out['raw_policy_violation']))
        return out

    def counters(self):
        return {k:int(getattr(self,k)) for k in ('envelope_calls','operator_calls','auxiliary_solves','linear_solves')}


class Domain:
    def __init__(self,oracle,z,certificate,m1):
        w = certificate/oracle.mdp.alpha
        self.heuristic_width_cap_active = w+.5 > 12
        span = min(w+.5,12.)
        qspan = min(oracle.mdp.gamma*w+.5,12.)
        self.lower = [np.full_like(z.y,np.exp(-span)),m1*np.exp(-qspan),np.full_like(z.x,1e-12*np.exp(-span))]
        self.upper = [np.full_like(z.y,np.exp(span)),m1*np.exp(qspan),np.full_like(z.x,np.exp(span))]
        # Include the transported point without altering it when boxes shrink.
        for i,a in enumerate(z.blocks()[:3]):
            self.lower[i] = np.minimum(self.lower[i],a*.9)
            self.upper[i] = np.maximum(self.upper[i],a*1.1)
        self.caps = [20*(1+np.abs(a)) for a in z.blocks()[3:]]
        self.primal_clips = self.dual_clips = 0

    def prox(self,z,f,primal_step,dual_step):
        blocks=[]
        for i,(a,g) in enumerate(zip(z.blocks()[:3],f.blocks()[:3])):
            raw=np.log(a)-primal_step*g
            lo,hi=np.log(self.lower[i]),np.log(self.upper[i])
            self.primal_clips+=int(np.count_nonzero((raw<lo)|(raw>hi)))
            blocks.append(np.exp(np.clip(raw,lo,hi)))
        for i,(a,g) in enumerate(zip(z.blocks()[3:],f.blocks()[3:])):
            raw=a-dual_step*g
            lo=-self.caps[i] if i==0 else 0.
            # Projection at zero is part of the multiplier update. Count
            # finite cap contacts separately from sign projection.
            self.dual_clips+=int(np.count_nonzero((raw>self.caps[i])|((raw<lo) if i==0 else False)))
            blocks.append(np.clip(raw,lo,self.caps[i]))
        return Point(*blocks)

    def as_dict(self):
        return {'lower':[a.tolist() for a in self.lower],'upper':[a.tolist() for a in self.upper],
                'caps':[a.tolist() for a in self.caps],
                'heuristic_width_cap_active':self.heuristic_width_cap_active,
                'primal_clips':self.primal_clips,'dual_clips':self.dual_clips}


def initial(oracle):
    m,J,P=oracle.envelope(np.ones(oracle.mdp.n_states))
    local=oracle.local(np.log(m))
    S,A=oracle.mdp.n_states,oracle.mdp.n_actions
    z=Point(np.ones(S),m,local.policy,np.zeros(S),np.zeros((S,A)),np.zeros(S),np.zeros_like(oracle.policies.b))
    z=oracle.flow_reset(z,P)
    cert=float(oracle.mdp.alpha*np.max(np.abs(local.log_g))/(1-oracle.mdp.gamma))
    return z,cert,Domain(oracle,z,cert,m)


def warm_start(mdp,policies,eta,beta,budget=2500,target=.2):
    begin=time.perf_counter()
    C=np.full(mdp.n_states,(mdp.reward.min()+mdp.reward.max())/(2*(1-mdp.gamma)))
    oracle=Oracle(mdp,policies,C)
    z,cert,domain=initial(oracle)
    cache=None; iterations=0; events=[]; history=[]
    best=(cert,oracle.center.copy(),z.copy(),0)
    total_primal_clips=total_dual_clips=0
    failure=None
    try:
        while oracle.envelope_calls < budget-1:
            f,m,P=oracle.operator(z)
            if iterations%25==0:
                metrics=oracle.quality(z,m)
                candidate=metrics['center_certificate']
                if candidate<best[0]: best=(candidate,oracle.center.copy(),z.copy(),iterations)
                if iterations%250==0:
                    history.append({'iteration':iterations,'calls':oracle.envelope_calls,**metrics})
                if candidate<=.8*cert or candidate/mdp.alpha<=target:
                    old_y=z.y.copy(); before=cert
                    oracle.center,z=recenter(oracle.center,z,mdp.alpha)
                    cert=candidate
                    z=oracle.flow_reset(z,P)
                    total_primal_clips+=domain.primal_clips;total_dual_clips+=domain.dual_clips
                    domain=Domain(oracle,z,cert,m/old_y[:,None])
                    events.append({'iteration':iterations,'calls':oracle.envelope_calls,'before':before,'after':cert})
                    cache=None
                    if cert/mdp.alpha<=target:
                        best=(cert,oracle.center.copy(),z.copy(),iterations)
                        break
                    # Already consumed a query; recompute the operator in the
                    # new coordinates rather than reusing an obsolete cache.
                    iterations+=1
                    continue
            direction=f if cache is None else f.extrapolate(cache)
            z=domain.prox(z,direction,eta,beta)
            cache=f;iterations+=1
    except (FloatingPointError,ValueError,np.linalg.LinAlgError) as exc:
        failure=str(exc)
    best_cert,best_center,best_z,best_iteration=best
    oracle.center,z=recenter(best_center,best_z,mdp.alpha)
    m,_,P=oracle.envelope(z.y)
    z=oracle.flow_reset(z,P)
    total_primal_clips+=domain.primal_clips;total_dual_clips+=domain.dual_clips
    domain=Domain(oracle,z,best_cert,m)
    return {'center':oracle.center.tolist(),'point':z.as_dict(),'certificate':best_cert,
            'target_reached':best_cert/mdp.alpha<=target,'iterations':iterations,
            'selected_iteration':best_iteration,'events':events,'history':history,
            'counters':oracle.counters(),'eta':eta,'beta':beta,'domain':domain.as_dict(),
            'primal_clips':total_primal_clips,'dual_clips':total_dual_clips,
            'failure':failure,'elapsed_seconds':time.perf_counter()-begin}


def divergence(a,b,eta,beta):
    value=sum(float(np.exp(_entropy_logs(x,y)).sum())/eta for x,y in zip(a.blocks()[:3],b.blocks()[:3]))
    value+=sum(float(np.sum((x-y)**2))/(2*beta) for x,y in zip(a.blocks()[3:],b.blocks()[3:]))
    return value


def refine(mdp,policies,warm,method,eta,beta,budget=8000,log_every=500):
    if method not in ('oe','mp') or min(eta,beta)<=0 or budget<10:
        raise ValueError('Invalid refinement settings')
    begin=time.perf_counter()
    oracle=Oracle(mdp,policies,warm['center'])
    z=Point.from_dict(warm['point'])
    m1,_,_=oracle.envelope(np.ones(mdp.n_states))
    domain=Domain(oracle,z,warm['certificate'],m1)
    initial_metrics=oracle.quality(z)
    average=z.copy();tail=z.copy();weight=tailweight=0.
    cache=None;scale=1.;iterations=rejects=0
    history=[];failure=None;next_log=log_every
    def record(kind,point):
        metrics=oracle.quality(point)
        history.append({'kind':kind,'iteration':iterations,'calls':oracle.envelope_calls,
                        'point':point.as_dict(),'step_scale':scale,'backtracks':rejects,**metrics})
        return metrics
    record('initial',z)
    try:
        while oracle.envelope_calls < budget-5:
            f,_,_=oracle.operator(z)
            if method=='oe':
                direction=f if cache is None else f.extrapolate(cache)
                nxt=domain.prox(z,direction,eta,beta)
                predictor=nxt;cache=f;weight_step=1.
            else:
                accepted=False
                while oracle.envelope_calls < budget-4:
                    pp=domain.prox(z,f,eta*scale,beta*scale)
                    fp,_,_=oracle.operator(pp)
                    nxt=domain.prox(z,fp,eta*scale,beta*scale)
                    lhs=sum(float(np.sum((a-b)*(p-n))) for a,b,p,n in zip(fp.blocks(),f.blocks(),pp.blocks(),nxt.blocks()))
                    rhs=.9*(divergence(pp,z,eta*scale,beta*scale)+divergence(nxt,pp,eta*scale,beta*scale))
                    if lhs<=rhs+1e-18:
                        accepted=True;break
                    scale*=.5;rejects+=1
                    if scale<1e-12:
                        raise FloatingPointError('Backtracking scale exhausted')
                if not accepted: break
                predictor=pp;weight_step=scale
            weight+=weight_step
            average=average.mixed(predictor,weight_step/weight)
            if oracle.envelope_calls>=budget/2:
                tailweight+=weight_step
                tail=tail.mixed(predictor,weight_step/tailweight)
            z=nxt;iterations+=1
            if method=='mp':scale=min(10.,scale*1.05)
            if oracle.envelope_calls>=next_log and oracle.envelope_calls<budget-7:
                record('last',z);record('average',average)
                next_log=oracle.envelope_calls+log_every
    except (FloatingPointError,ValueError,np.linalg.LinAlgError) as exc:
        failure=str(exc)
    last_metrics=record('last',z)
    avg_metrics=record('average',average)
    tail_metrics=record('tail_average',tail if tailweight else average)
    return {'method':method,'eta':eta,'beta':beta,'center':oracle.center.tolist(),
            'initial_quality':initial_metrics,'last_quality':last_metrics,'average_quality':avg_metrics,
            'tail_quality':tail_metrics,'last':z.as_dict(),'average':average.as_dict(),
            'tail_average':(tail if tailweight else average).as_dict(),
            'history':history,'counters':oracle.counters(),'iterations':iterations,
            'backtracks':rejects,'final_step_scale':scale,'failure':failure,
            'domain':domain.as_dict(),'elapsed_seconds':time.perf_counter()-begin}
