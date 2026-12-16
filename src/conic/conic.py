"""Native sparse exponential-cone formulation for forward-KL robust MDPs.

Based on Grand-Clément and Petrik, arXiv:2209.10187v2, Appendix E.2,
derived from the *actionwise* dual in Section 5.1. No Bellman calls occur
inside optimization. ``alpha`` is the policy KL coefficient, not a dual
variable. Clarabel uses K_exp={(u,v,w): v exp(u/v) <= w}, including closure;
this reverses the first/last coordinates of the paper's cone convention.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import clarabel
import numpy as np
from scipy import sparse
from scipy.special import logsumexp

from rmdp.core import bellman


@dataclass
class ConicModel:
    P: object
    objective: np.ndarray
    A: object
    b: np.ndarray
    cones: list
    offset: float
    metadata: dict


class _Builder:
    """Append affine cone coordinates b-Az without dense matrices."""
    def __init__(self):
        self.n = 0
        self.linear = []
        self.exponential = []

    def var(self, count=1):
        out = np.arange(self.n, self.n + count)
        self.n += count
        return int(out[0]) if count == 1 else out

    @staticmethod
    def expr(terms=(), constant=0.):
        return (list(terms), float(constant))

    def nonnegative(self, terms=(), constant=0.):
        self.linear.append(self.expr(terms, constant))

    def exp(self, u, v, w):
        self.exponential.append((u, v, w))

    def finish(self, x):
        rows, columns, data, rhs = [], [], [], []
        coordinates = self.linear + [e for cone in self.exponential for e in cone]
        for i, (terms, constant) in enumerate(coordinates):
            rhs.append(constant)
            for col, value in terms:
                rows.append(i)
                columns.append(col)
                data.append(-value)
        A = sparse.csc_matrix((data, (rows, columns)), shape=(len(rhs), self.n))
        objective = np.zeros(self.n)
        objective[x] = -1.
        cones = [clarabel.NonnegativeConeT(len(self.linear))]
        cones += [clarabel.ExponentialConeT() for _ in self.exponential]
        return (sparse.csc_matrix((self.n, self.n)), objective, A,
                np.asarray(rhs), cones)


def build_conic(mdp, scaling="midpoint"):
    """Build an equivalent global convex program using only input arrays.

    ``raw`` uses x=exp(V/alpha) for nonnegative rewards (for signed rewards,
    subtract the minimum reward first). ``midpoint`` uses a scalar reward
    translation C=(r_min+r_max)/(2(1-gamma)), x=exp((V-C)/alpha).
    Both use mathematically valid lower reward bounds and exact nominal supports.
    Zero-radius and singleton rows use the nominal geometric-mean dual,
    avoiding nonattainment of the KL multiplier at radius zero.
    """
    if scaling not in ("raw", "midpoint"):
        raise ValueError("scaling must be raw or midpoint")
    S, A = mdp.reward.shape
    gamma, alpha = mdp.gamma, mdp.alpha
    rmin, rmax = float(mdp.reward.min()), float(mdp.reward.max())
    offset = (min(0., rmin)/(1-gamma) if scaling == "raw" else
              (rmin+rmax)/(2*(1-gamma)))
    log_lower = (rmin/(1-gamma)-offset)/alpha
    log_upper = (rmax/(1-gamma)-offset)/alpha
    if max(abs(log_lower), abs(log_upper)) > 600:
        raise FloatingPointError("Reward bounds exceed safe exponential range")
    # For the raw nonnegative formulation the paper's lower bound is x>=1.
    lower = 1. if scaling == "raw" else np.exp(log_lower)
    upper = np.exp(log_upper)
    weights = mdp.prior*np.exp((mdp.reward-(1-gamma)*offset)/alpha)
    b = _Builder()
    x = np.atleast_1d(b.var(S))
    h = np.asarray(b.var(S*A)).reshape(S, A)
    for j in range(S):
        b.nonnegative([(x[j], 1)], -lower)
    c = (1-gamma)/gamma
    d = (1+np.log(gamma))/gamma
    n_robust, support_entries = 0, 0
    for s in range(S):
        b.nonnegative([(h[s, a], weights[s, a]) for a in range(A)] + [(x[s], -1)])
        for a in range(A):
            support = np.flatnonzero(mdp.transition[s, a] > 0)
            p = mdp.transition[s, a, support]
            K = len(support)
            support_entries += K
            lam, u = b.var(), b.var()
            z = np.atleast_1d(b.var(K))
            for i, j in enumerate(support):
                b.exp(b.expr([(z[i], 1)]), b.expr([(lam, 1)]), b.expr([(x[j], 1)]))
            b.exp(b.expr([(u, 1)]), b.expr([(lam, 1)]), b.expr(constant=1))
            b.nonnegative([(lam, 1)])
            if mdp.radius[s, a] == 0 or K == 1:
                b.nonnegative([(z[i], p[i]) for i in range(K)] +
                              [(u, c), (lam, d), (h[s, a], -1)])
                continue
            n_robust += 1
            xi, q = b.var(), b.var()
            y, k = np.atleast_1d(b.var(K)), np.atleast_1d(b.var(K))
            b.nonnegative([(xi, 1)])
            b.nonnegative([(xi, 1)] + [(ki, -1) for ki in k])
            for i in range(K):
                # k_i >= xi*p_i*exp((y_i-q)/xi), valid also at xi=0.
                b.exp(b.expr([(y[i], 1), (q, -1), (xi, np.log(p[i]))]),
                      b.expr([(xi, 1)]), b.expr([(k[i], 1)]))
                # Keep a separate hypograph h[s,a] BEFORE action aggregation.
                b.nonnegative([(z[i], 1), (y[i], 1), (u, c), (lam, d),
                               (xi, -mdp.radius[s, a]), (q, -1), (h[s, a], -1)])
    data = b.finish(x)
    return ConicModel(*data, offset, {
        "scaling": scaling, "offset": offset, "variables": b.n,
        "linear_cone_dimension": len(b.linear),
        "exponential_cones": len(b.exponential), "matrix_nnz": int(data[2].nnz),
        "supported_transition_entries": support_entries, "robust_rows": n_robust,
        "x_lower": float(lower), "implied_x_upper": float(upper),
        "weight_min": float(weights.min()), "weight_max": float(weights.max()),
    })


def check_q(mdp, q, target):
    """Common Q residual in original units; independent of solver status.

    Numerical floating-point check, not an interval-arithmetic certificate.
    One additional Bellman call is charged to the returned solution.
    """
    v = mdp.alpha*logsumexp(np.log(mdp.prior)+q/mdp.alpha, axis=1)
    _, tq = bellman(mdp, v)
    residual = float(np.max(np.abs(tq-q)))
    certificate = residual/(1-mdp.gamma)
    policy = np.exp(np.log(mdp.prior)+(q-v[:, None])/mdp.alpha)
    return {"v": v, "q": q, "policy": policy,
            "q_residual": residual, "q_certificate": certificate,
            "accepted": bool(certificate <= target)}


def solve_conic(mdp, *, scaling="midpoint", tolerance=1e-9,
                target=1e-3, max_seconds=30., verbose=False):
    """Input arrays to recovered, independently verified solution, one thread."""
    started = time.perf_counter()
    model = build_conic(mdp, scaling)
    assembled = time.perf_counter()
    settings = clarabel.DefaultSettings()
    settings.verbose = verbose
    settings.max_threads = 1
    settings.max_iter = 200
    settings.time_limit = max_seconds
    settings.tol_gap_abs = tolerance
    settings.tol_gap_rel = tolerance
    settings.tol_feas = tolerance
    settings.direct_solve_method = "qdldl"
    solver = clarabel.DefaultSolver(model.P, model.objective, model.A,
                                    model.b, model.cones, settings)
    ready = time.perf_counter()
    solution = solver.solve()
    optimized = time.perf_counter()
    out = {"solver_status": str(solution.status), "iterations": solution.iterations,
           "conic_primal_residual": float(solution.r_prim),
           "conic_dual_residual": float(solution.r_dual),
           "conic_objective": float(solution.obj_val),
           "conic_dual_objective": float(solution.obj_val_dual),
           "assembly_seconds": assembled-started, "setup_seconds": ready-assembled,
           "optimization_seconds": optimized-ready,
           "native_solve_seconds": float(solution.solve_time),
           "conic_model": model.metadata, "tolerance": tolerance}
    x = np.asarray(solution.x[:mdp.n_states])
    if np.all(np.isfinite(x)) and np.all(x > 0):
        raw_v = model.offset + mdp.alpha*np.log(x)
        _, q = bellman(mdp, raw_v)
        out.update(check_q(mdp, q, target))
        out["raw_v"] = raw_v
        out["diagnostic_bellman_calls"] = 2
    else:
        out.update(accepted=False, failure="nonpositive_or_nonfinite_x")
    out["recovery_verification_seconds"] = time.perf_counter()-optimized
    out["elapsed_seconds"] = time.perf_counter()-started
    return out
