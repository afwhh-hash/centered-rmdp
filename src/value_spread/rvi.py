"""Reproduce the two RVI comparisons on the mixed-successor Garnets."""

import numpy as np
from scipy.special import logsumexp

from rmdp.comparison import initial_center
from rmdp.core import bellman


def soft_value(mdp, q):
    return mdp.alpha * logsumexp(np.log(mdp.prior) + q / mdp.alpha, axis=1)


def residual_bound(mdp, backed_up, current):
    return float(np.max(np.abs(backed_up - current))) / (1.0 - mdp.gamma)


def warm_rvi(mdp, target, budget):
    """Return the first certified center and its already computed action values."""
    center = initial_center(mdp)
    for calls in range(1, budget + 1):
        updated, q = bellman(mdp, center)
        bound = residual_bound(mdp, updated, center)
        if bound <= target:
            return center, q, calls, bound
        center = updated
    raise RuntimeError("RVI exhausted its warm-start budget.")


def refine_rvi(mdp, q, target, budget):
    """One full backup both checks the current Q and produces the next iterate."""
    v = soft_value(mdp, q)
    for calls in range(1, budget + 1):
        v, updated = bellman(mdp, v)
        bound = residual_bound(mdp, updated, q)
        if calls == 1:
            initial_bound = bound
        if bound <= target:
            return q, calls, bound, initial_bound
        q = updated
    raise RuntimeError("RVI exhausted its refinement budget.")


def audit_endpoint(mdp, q, bound, reference_q, reference_bound, target):
    """Post-run checks. The archived reference never enters the iteration."""
    _, checked = bellman(mdp, soft_value(mdp, q))
    np.testing.assert_allclose(residual_bound(mdp, checked, q), bound, atol=1e-11, rtol=0)
    error = float(np.max(np.abs(q - reference_q)))
    if not (error <= bound + reference_bound + 1e-10 and bound <= target):
        raise ValueError("Returned Q failed the endpoint check.")
    return error
