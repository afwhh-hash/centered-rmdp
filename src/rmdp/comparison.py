"""Center initialization, evaluation-only reference saddle and domain checks."""
import numpy as np
from .core import Point
from .kl import solve_kl_rows


def selected_reference_saddle(mdp, center, c, reference):
    """Evaluation-only KKT multiplier, solved in value-space coordinates.

    At the solution, J.T A.T = gamma D_y^-1 P_pi.T D_y. Solve the
    stochastic-matrix system rather than its potentially badly scaled
    similarity transform. Scaling y by a common factor cancels in mu.
    """
    y=np.exp((reference['v']-center)/mdp.alpha)
    q=np.exp((reference['q']-center[:,None])/mdp.alpha)
    inner=solve_kl_rows(mdp.transition.reshape(-1,mdp.n_states),reference['v'],mdp.radius.ravel())
    logits=np.log(mdp.prior)+(reference['q']-reference['v'][:,None])/mdp.alpha
    pi=np.exp(logits-np.max(logits,axis=1,keepdims=True))
    pi/=pi.sum(axis=1,keepdims=True)
    transition=np.einsum('sa,saj->sj',pi,inner.probabilities.reshape(mdp.n_states,mdp.n_actions,mdp.n_states))
    ys=y/y.max()
    mu=np.linalg.solve(np.eye(mdp.n_states)-mdp.gamma*transition.T,ys*c)/ys
    return Point(y,q,mu,mdp.prior*mu[:,None])


def domain_contains_relative(domain, point, tolerance=1e-12):
    """Allow roundoff at very large box faces, but never nonfinite points."""
    return all(np.all(np.isfinite(a)) and np.allclose(a,b,rtol=tolerance,atol=tolerance)
               for a,b in zip(point.blocks(),domain.project(point).blocks()))


def initial_center(mdp):
    if mdp.metadata.get('environment') == 'frozen_lake' or 'frozen-lake' in mdp.name:
        return mdp.reward.mean(axis=1)
    return np.full(mdp.n_states,(mdp.reward.min()+mdp.reward.max())/(2*(1-mdp.gamma)))
