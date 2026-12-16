"""Compute warm-start bounds in log coordinates and check numerical range."""
from dataclasses import dataclass, asdict
import numpy as np
from .core import Domain


@dataclass(frozen=True)
class BoxCaps:
    primal_min: float = 1e-110
    primal_max: float = 1e110
    dual_max: float = 1e8

    def validate(self):
        if not np.all(np.isfinite([self.primal_min,self.primal_max,self.dual_max])):
            raise ValueError('Caps must be finite')
        if not 0<self.primal_min<1<self.primal_max or self.dual_max<=0:
            raise ValueError('Require 0 < primal_min < 1 < primal_max and positive dual_max')


def capped_domain(oracle,certificate,caps,xi=.15,rho=.5,*,check_gradient_headroom=True):
    """Compute the original box logs, then cap before exponentiation.

    A caller that checks arithmetic at every iterate can use the full box
    even when a worst-case product across all its faces could overflow.
    """
    caps.validate()
    if not np.all(np.isfinite([certificate,xi,rho])) or certificate<0 or min(xi,rho)<=0:
        raise ValueError('Invalid certificate or margins')
    mdp=oracle.mdp;w=certificate/mdp.alpha
    m1,_=oracle.envelope(np.ones(mdp.n_states));log_m=np.log(m1)
    lo,hi=np.log(caps.primal_min),np.log(caps.primal_max)
    raw_y=np.array([-w-xi,w+xi]);raw_ql=log_m-mdp.gamma*w-xi;raw_qu=log_m+mdp.gamma*w+xi
    raw_b=float(np.logaddexp(np.log(np.sum(oracle.c)/(1-mdp.gamma))+2*w,np.log(rho)))
    logs_y=np.clip(raw_y,lo,hi);logs_ql=np.clip(raw_ql,lo,hi);logs_qu=np.clip(raw_qu,lo,hi)
    log_b=min(raw_b,np.log(caps.dual_max))
    active=dict(y_lower=bool(raw_y[0]<lo),y_upper=bool(raw_y[1]>hi),
        q_lower_count=int(np.count_nonzero(raw_ql<lo)),q_upper_count=int(np.count_nonzero(raw_qu>hi)),
        dual=bool(raw_b>np.log(caps.dual_max)))
    # Homogeneity bounds m(y) <= m(1)*y_upper**gamma. This conservative
    # bound checks both J and J.T*lambda without forming dangerous products.
    gradient_log_bound=float(np.max(log_m)+mdp.gamma*logs_y[1]-logs_y[0]+log_b+
                             np.log(mdp.gamma*mdp.n_states*mdp.n_actions))
    if check_gradient_headroom and gradient_log_bound>695:
        raise ValueError('Caps leave insufficient floating-point headroom for the oracle gradient')
    domain=Domain(float(np.exp(logs_y[0])),float(np.exp(logs_y[1])),np.exp(logs_ql),np.exp(logs_qu),
                  float(np.exp(log_b)),certificate)
    metadata=dict(caps=asdict(caps),cap_active=any(active.values()),capped_faces=active,
        domain_certified=not any(active.values()),original_builder_representable=bool(2*w<=650),
        original_logs=dict(y_lower=float(raw_y[0]),y_upper=float(raw_y[1]),
            q_lower_min=float(raw_ql.min()),q_upper_max=float(raw_qu.max()),dual_bound=raw_b),
        maximum_gradient_log_bound=gradient_log_bound)
    return domain,metadata
