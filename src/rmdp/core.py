"""Bellman references and the paper's lifted saddle operator and mixed prox.

The Bellman solver is an independent evaluation baseline. Neither refinement
method calls it to update its iterates.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp, xlogy
from .kl import solve_kl_rows


@dataclass
class Point:
    y: np.ndarray
    q: np.ndarray
    mu: np.ndarray
    lam: np.ndarray

    def copy(self):
        return Point(*(x.copy() for x in self.blocks()))

    def blocks(self):
        return self.y, self.q, self.mu, self.lam

    def flat(self):
        return np.concatenate([x.ravel() for x in self.blocks()])

    def scaled(self, scale):
        return Point(*(scale * x for x in self.blocks()))

    def plus(self, other, scale=1.0):
        return Point(*(x + scale * v for x, v in zip(self.blocks(), other.blocks())))


@dataclass
class Domain:
    y_lower: float
    y_upper: float
    q_lower: np.ndarray
    q_upper: np.ndarray
    dual_bound: float
    certificate: float

    def project(self, z):
        return Point(np.clip(z.y, self.y_lower, self.y_upper),
                     np.clip(z.q, self.q_lower, self.q_upper),
                     np.clip(z.mu, -self.dual_bound, self.dual_bound),
                     np.clip(z.lam, 0, self.dual_bound))

    def contains(self, z, atol=1e-12):
        return max(np.max(np.abs(a-b)) for a,b in
                   zip(z.blocks(), self.project(z).blocks())) <= atol


def aggregate(prior, q):
    return np.sum(prior * q, axis=1)


def prox(z, g, domain, eta, beta):
    """Negative entropy on y,q; Euclidean geometry on mu,lambda."""
    if not np.all(np.isfinite([eta,beta])) or eta <= 0 or beta <= 0:
        raise ValueError('eta and beta must be positive')
    # Clip in log space BEFORE exponentiating to avoid overflow.
    return Point(
        np.exp(np.clip(np.log(z.y)-eta*g.y,
                       np.log(domain.y_lower), np.log(domain.y_upper))),
        np.exp(np.clip(np.log(z.q)-eta*g.q,
                       np.log(domain.q_lower), np.log(domain.q_upper))),
        np.clip(z.mu-beta*g.mu, -domain.dual_bound, domain.dual_bound),
        np.clip(z.lam-beta*g.lam, 0, domain.dual_bound))


class SaddleOracle:
    """Exact or fresh empirical oracle. Counters exclude external diagnostics."""
    def __init__(self, mdp, center, c=None, kappa=0.0, batch_size=None, seed=0):
        self.mdp = mdp
        self.center = np.array(center, dtype=float, copy=True)
        if self.center.shape != (mdp.n_states,) or not np.all(np.isfinite(self.center)):
            raise ValueError('Invalid center')
        self.c = np.ones(mdp.n_states) if c is None else np.asarray(c, dtype=float)
        if self.c.shape != (mdp.n_states,) or not np.all(np.isfinite(self.c)) or not np.all(self.c > 0):
            raise ValueError('c must be strictly positive with one entry per state')
        if not np.isfinite(kappa) or kappa < 0:
            raise ValueError('kappa must be finite and nonnegative')
        if batch_size is not None and (not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
            raise ValueError('batch_size must be a positive integer')
        self.kappa, self.batch_size = kappa, batch_size
        self.rng = np.random.default_rng(seed)
        self.calls = 0
        self.envelope_calls = 0
        self.samples = 0

    def envelope(self, y):
        mdp = self.mdp
        if np.any(y <= 0) or not np.all(np.isfinite(y)):
            raise ValueError('y must be finite and strictly positive')
        nominal = mdp.transition
        if self.batch_size is not None:
            nominal = mdp.sample_nominal(self.batch_size, self.rng)
            self.samples += self.batch_size * mdp.n_states * mdp.n_actions
        self.envelope_calls += 1
        values = self.center + mdp.alpha * np.log(y)
        inner = solve_kl_rows(nominal.reshape(-1, mdp.n_states), values,
                              mdp.radius.ravel(), self.kappa)
        log_m = (mdp.reward-self.center[:,None]+mdp.gamma*inner.value.reshape(mdp.reward.shape))/mdp.alpha
        if np.max(np.abs(log_m)) > 700:
            raise FloatingPointError('Envelope exceeds safe exponential range; increase alpha or improve center')
        m = np.exp(log_m)
        jac = mdp.gamma*m.ravel()[:,None]*inner.probabilities/y[None,:]
        return m, jac

    def __call__(self, z):
        self.calls += 1
        m, jac = self.envelope(z.y)
        prior = self.mdp.prior
        f = Point(-self.c+z.mu-jac.T@z.lam.ravel(),
                  -prior*z.mu[:,None]+z.lam,
                  aggregate(prior,z.q)-z.y, m-z.q)
        return f, m


def build_domain(oracle, certificate, xi=0.15, rho=0.5):
    if not np.all(np.isfinite([certificate,xi,rho])) or certificate < 0 or xi <= 0 or rho <= 0:
        raise ValueError('Invalid certificate or strict-containment margin')
    mdp = oracle.mdp
    w = certificate/mdp.alpha
    if 2*w > 650:
        raise ValueError('Initial certificate / alpha is too large; use an easier setting or a better center')
    m1, _ = oracle.envelope(np.ones(mdp.n_states))
    return Domain(np.exp(-w-xi), np.exp(w+xi),
                  m1*np.exp(-mdp.gamma*w-xi),
                  m1*np.exp(mdp.gamma*w+xi),
                  np.sum(oracle.c)/(1-mdp.gamma)*np.exp(2*w)+rho,
                  certificate)


def reset_dual(oracle, z, domain, theta=1.0):
    _, jac = oracle.envelope(z.y)
    s, a = oracle.mdp.n_states, oracle.mdp.n_actions
    # J.T A.T, without constructing the mostly-zero aggregation matrix.
    jt_at = np.einsum('saj,sa->js', jac.reshape(s,a,s), oracle.mdp.prior)
    mu = np.linalg.lstsq(np.eye(s)-jt_at, oracle.c, rcond=None)[0]
    lam = oracle.mdp.prior*mu[:,None]
    b = domain.dual_bound
    mu = np.clip(mu, -b, b)
    lam = np.clip(lam, 0, b)
    return Point(z.y.copy(), z.q.copy(),
                 np.clip((1-theta)*z.mu+theta*mu, -b,b),
                 np.clip((1-theta)*z.lam+theta*lam, 0,b))


def bellman(mdp, values, kappa=0.0):
    inner = solve_kl_rows(mdp.transition.reshape(-1,mdp.n_states), values,
                         mdp.radius.ravel(), kappa)
    q = mdp.reward + mdp.gamma*inner.value.reshape(mdp.reward.shape)
    v = mdp.alpha*logsumexp(np.log(mdp.prior)+q/mdp.alpha, axis=1)
    return v, q


def value_iteration(mdp, kappa=0.0, tolerance=1e-11, max_iterations=10000):
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError('Invalid reference solver tolerance/budget')
    v = np.zeros(mdp.n_states)
    for iteration in range(1,max_iterations+1):
        v_next, _ = bellman(mdp, v, kappa)
        if np.max(np.abs(v_next-v))/(1-mdp.gamma) <= tolerance:
            v = v_next
            tv,q = bellman(mdp,v,kappa)
            policy = np.exp(np.log(mdp.prior)+q/mdp.alpha-tv[:,None]/mdp.alpha)
            return {'v':v, 'q':q, 'policy':policy, 'iterations':iteration,
                    'certificate':float(np.max(np.abs(tv-v))/(1-mdp.gamma))}
        v = v_next
    raise RuntimeError('Reference value iteration failed to converge')


def evaluate_policy(mdp, policy, kappa=0.0, tolerance=1e-11, max_iterations=10000):
    policy = np.asarray(policy, dtype=float)
    if policy.shape != mdp.reward.shape or np.any(policy < 0) or not np.allclose(policy.sum(axis=1),1):
        raise ValueError('Invalid policy')
    entropy_cost = mdp.alpha*np.sum(xlogy(policy, policy/mdp.prior),axis=1)
    v = np.zeros(mdp.n_states)
    for _ in range(max_iterations):
        _,q = bellman(mdp,v,kappa)
        nxt = np.sum(policy*q,axis=1)-entropy_cost
        if np.max(np.abs(nxt-v))/(1-mdp.gamma) <= tolerance:
            return nxt
        v = nxt
    raise RuntimeError('Policy evaluation failed to converge')


def recover(mdp, center, z):
    q = center[:,None] + mdp.alpha*np.log(z.q)
    aq = aggregate(mdp.prior,z.q)
    return {'q':q, 'v':center+mdp.alpha*np.log(aq),
            'state_block_v':center+mdp.alpha*np.log(z.y),
            'policy':mdp.prior*z.q/aq[:,None]}


def diagnostics(mdp, center, z, reference=None, kappa=0.0, policy_loss=False):
    rec = recover(mdp,center,z)
    _,tq = bellman(mdp,rec['v'],kappa)
    residual = float(np.max(np.abs(tq-rec['q'])))
    oracle = SaddleOracle(mdp,center,kappa=kappa)
    m,_ = oracle.envelope(z.y)
    out = {'q_bellman_residual':residual,
           'q_error_certificate':residual/(1-mdp.gamma),
           'equality_residual':float(np.max(np.abs(z.y-aggregate(mdp.prior,z.q)))),
           'inequality_violation':float(max(0,np.max(z.q-m)))}
    if reference is not None:
        out['q_error'] = float(np.max(np.abs(rec['q']-reference['q'])))
        out['v_error'] = float(np.max(np.abs(rec['v']-reference['v'])))
        if policy_loss:
            pv = evaluate_policy(mdp,rec['policy'],kappa)
            out['policy_loss'] = float(np.max(reference['v']-pv))
            if 'start_state' in mdp.metadata:
                out['start_policy_value'] = float(pv[mdp.metadata['start_state']])
                out['start_optimal_value'] = float(reference['v'][mdp.metadata['start_state']])
    return out


def restricted_gap(mdp, warm, z, kappa=0.0, max_iterations=500):
    """Numerical bracket of the compact saddle gap, in objective units.

    Max over the dual box and min over q are analytic. Min over y is convex.
    A first-order supporting plane bounds its remaining optimization error,
    so solver termination alone is never treated as an exact gap certificate.
    Inner KL solves have floating-point tolerance; this is not interval arithmetic.
    """
    from scipy.optimize import minimize
    oracle = SaddleOracle(mdp,warm.center,c=warm.c,kappa=kappa)
    d = warm.domain
    m,_ = oracle.envelope(z.y)
    dual_max = (-warm.c@z.y+d.dual_bound*np.sum(np.abs(z.y-aggregate(mdp.prior,z.q)))
                +d.dual_bound*np.sum(np.maximum(z.q-m,0)))
    q_coefficient = z.lam-mdp.prior*z.mu[:,None]
    q_minimum = np.sum(q_coefficient*np.where(q_coefficient>=0,d.q_lower,d.q_upper))
    def objective(y):
        m,jac = oracle.envelope(y)
        val = (z.mu-warm.c)@y-np.sum(z.lam*m)
        grad = z.mu-warm.c-jac.T@z.lam.ravel()
        return val,grad
    solution = minimize(objective,z.y,jac=True,method='L-BFGS-B',
                        bounds=[(d.y_lower,d.y_upper)]*mdp.n_states,
                        options={'maxiter':max_iterations,'ftol':1e-14,'gtol':1e-10,'maxls':40})
    value,gradient = objective(solution.x)
    tangent_correction = np.sum(gradient*(np.where(gradient>=0,d.y_lower,d.y_upper)-solution.x))
    lower = max(0.0,float(dual_max-q_minimum-value))
    upper = max(lower,float(dual_max-q_minimum-value-tangent_correction))
    return {'gap_lower':lower,'gap_upper':upper,
            'gap_minimizer_converged':bool(solution.success),
            'gap_bracket_width':upper-lower}
