"""Global forward-KL conic program in arbitrary statewise value coordinates.

For a supplied, reference-free center c, set x_j=exp((V_j-c_j)/alpha),
c0=mean(c) and delta_j=(c_j-c0)/alpha.  The transformed Bellman action
envelope factors as

    prior_sa exp((r_sa-c_s+gamma*c0)/alpha)
        * inf_p exp(gamma * sum_j p_j (log(x_j)+delta_j)).

The scalar Fenchel dual therefore replaces the original perspective-log
constraint by ExpCone(z_j-lambda*delta_j, lambda, x_j).  The actionwise KL
dual and all other cones are unchanged.  Each monomial remains concave,
so maximizing sum(x) over its hypograph selects the same robust Bellman fixed
point.  This is a coordinate change of the global program, not a local solve.

An optional supplied b must be a valid numerical sup-error bound for c,
normally ||T(c)-c||_infinity/(1-gamma), computed and charged by the caller.
Then x>=exp(-b/alpha) retains the optimum.  Otherwise the ordinary global
reward lower bound is used.  No Bellman calls occur inside optimization;
recovery and the original-Q verification make two calls after optimization.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import clarabel
import numpy as np

from conic.conic import _Builder, check_q
from rmdp.core import bellman


@dataclass
class CenteredConicModel:
    P: object
    objective: np.ndarray
    A: object
    b: np.ndarray
    cones: list
    center: np.ndarray
    metadata: dict


def build_centered_conic(mdp, center, center_certificate=None, *, row_local_offsets=False):
    """Assemble a sparse exact lift with input-only statewise coordinates.

    ``center_certificate`` is a caller-certified floating-point bound, not
    independently established here. Its preparation/checking cost belongs to
    the caller's complete pipeline. This function never uses a reference.

    With row_local_offsets, the common offset in each action envelope is
    the nominal mean of the supplied successor centers in that row. This
    leaves the envelope and the cone program's feasible x unchanged because
    every admissible transition row has mass one.
    """
    S, A = mdp.reward.shape
    center = np.array(center, dtype=float, copy=True)
    if center.shape != (S,) or not np.all(np.isfinite(center)):
        raise ValueError("center must have one finite entry per state")
    gamma, alpha = mdp.gamma, mdp.alpha
    c0 = float(np.mean(center))
    offsets = (mdp.transition @ center if row_local_offsets
               else np.full(mdp.reward.shape, c0))
    if center_certificate is None:
        rmin, rmax = float(mdp.reward.min()), float(mdp.reward.max())
        log_lower = (rmin/(1-gamma)-center)/alpha
        log_upper = (rmax/(1-gamma)-center)/alpha
        bound_kind = "global_reward_bounds"
    else:
        certificate = float(center_certificate)
        if not np.isfinite(certificate) or certificate < 0:
            raise ValueError("center_certificate must be finite and nonnegative")
        log_lower = np.full(S, -certificate/alpha)
        log_upper = np.full(S, certificate/alpha)
        bound_kind = "supplied_numerical_center_certificate"
    if max(float(np.max(np.abs(log_lower))), float(np.max(np.abs(log_upper)))) > 600:
        raise FloatingPointError("Transformed bounds exceed safe exponential range")
    log_weights = np.log(mdp.prior)+(mdp.reward-center[:, None]+gamma*offsets)/alpha
    if np.max(np.abs(log_weights)) > 600:
        raise FloatingPointError("Centered row weights exceed safe exponential range")
    lower, upper, weights = np.exp(log_lower), np.exp(log_upper), np.exp(log_weights)

    b = _Builder()
    x = np.atleast_1d(b.var(S))
    h = np.asarray(b.var(S*A)).reshape(S, A)
    for j in range(S):
        b.nonnegative([(x[j], 1)], -lower[j])
    entropy_c = (1-gamma)/gamma
    entropy_d = (1+np.log(gamma))/gamma
    n_robust = support_entries = 0
    for s in range(S):
        b.nonnegative([(h[s, a], weights[s, a]) for a in range(A)] + [(x[s], -1)])
        for a in range(A):
            support = np.flatnonzero(mdp.transition[s, a] > 0)
            p = mdp.transition[s, a, support]
            K = len(support)
            delta = (center[support]-offsets[s, a])/alpha
            support_entries += K
            lam, u = b.var(), b.var()
            z = np.atleast_1d(b.var(K))
            for i, j in enumerate(support):
                b.exp(b.expr([(z[i], 1), (lam, -delta[i])]),
                      b.expr([(lam, 1)]), b.expr([(x[j], 1)]))
            b.exp(b.expr([(u, 1)]), b.expr([(lam, 1)]), b.expr(constant=1))
            b.nonnegative([(lam, 1)])
            if mdp.radius[s, a] == 0 or K == 1:
                b.nonnegative([(z[i], p[i]) for i in range(K)] +
                              [(u, entropy_c), (lam, entropy_d), (h[s, a], -1)])
                continue
            n_robust += 1
            xi, q = b.var(), b.var()
            y, k = np.atleast_1d(b.var(K)), np.atleast_1d(b.var(K))
            b.nonnegative([(xi, 1)])
            b.nonnegative([(xi, 1)] + [(ki, -1) for ki in k])
            for i in range(K):
                b.exp(b.expr([(y[i], 1), (q, -1), (xi, np.log(p[i]))]),
                      b.expr([(xi, 1)]), b.expr([(k[i], 1)]))
                b.nonnegative([(z[i], 1), (y[i], 1), (u, entropy_c), (lam, entropy_d),
                               (xi, -mdp.radius[s, a]), (q, -1), (h[s, a], -1)])
    data = b.finish(x)
    return CenteredConicModel(*data, center, {
        "scaling": "statewise_center", "center": center.tolist(),
        "common_center_level": c0, "center_span_over_alpha": float(np.ptp(center)/alpha),
        "offset_rule": "nominal_successor_mean" if row_local_offsets else "global_mean",
        "center_certificate": None if center_certificate is None else float(center_certificate),
        "bound_kind": bound_kind, "variables": b.n,
        "linear_cone_dimension": len(b.linear), "exponential_cones": len(b.exponential),
        "matrix_nnz": int(data[2].nnz), "supported_transition_entries": support_entries,
        "robust_rows": n_robust, "x_lower_min": float(lower.min()),
        "x_lower_max": float(lower.max()), "implied_x_upper_max": float(upper.max()),
        "weight_min": float(weights.min()), "weight_max": float(weights.max()),
    })


def solve_centered_conic(mdp, center, center_certificate, target,
                         tolerance=1e-8, max_seconds=30., verbose=False, *,
                         row_local_offsets=False):
    """Return a globally optimized, original-Q-verified conic solution.

    Preparation of ``center`` and its numerical certificate is external and
    must be charged in the complete comparison. Assembly, setup, solve,
    recovery, and required Q checking are included in ``elapsed_seconds``.
    ``center_certificate=None`` uses the valid global reward bounds.
    """
    if not np.isfinite(target) or target <= 0:
        raise ValueError("target must be finite and positive")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if not np.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("max_seconds must be finite and positive")
    started = time.perf_counter()
    model = build_centered_conic(
        mdp, center, center_certificate, row_local_offsets=row_local_offsets,
    )
    assembled = time.perf_counter()
    settings = clarabel.DefaultSettings()
    settings.verbose = verbose
    settings.max_threads = 1
    settings.max_iter = 200
    settings.time_limit = max_seconds
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = tolerance
    settings.direct_solve_method = "qdldl"
    solver = clarabel.DefaultSolver(model.P, model.objective, model.A, model.b,
                                    model.cones, settings)
    ready = time.perf_counter()
    solution = solver.solve()
    optimized = time.perf_counter()
    status = str(solution.status)
    out = {
        "solver_status": status, "status": status, "iterations": solution.iterations,
        "conic_primal_residual": float(solution.r_prim),
        "conic_dual_residual": float(solution.r_dual),
        "conic_objective": float(solution.obj_val),
        "conic_dual_objective": float(solution.obj_val_dual),
        "assembly_seconds": assembled-started, "setup_seconds": ready-assembled,
        "optimization_seconds": optimized-ready,
        "native_solve_seconds": float(solution.solve_time),
        "conic_model": model.metadata, "tolerance": float(tolerance),
        "target": float(target), "center": model.center.copy(),
        "center_certificate": None if center_certificate is None else float(center_certificate),
    }
    x = np.asarray(solution.x[:mdp.n_states])
    calls = 0
    if np.all(np.isfinite(x)) and np.all(x > 0):
        raw_v = model.center+mdp.alpha*np.log(x)
        _, q = bellman(mdp, raw_v)
        calls += 1
        out.update(check_q(mdp, q, target))
        calls += 1
        out.update(raw_v=raw_v, certificate=out["q_certificate"],
                   q_error_certificate=out["q_certificate"],
                   residual_certificate=out["q_certificate"])
    else:
        out.update(accepted=False, failure="nonpositive_or_nonfinite_x")
    out["diagnostic_bellman_calls"] = calls
    out["counters"] = dict(verification_calls=calls, total_calls=calls,
                            row_solves=calls*mdp.n_states*mdp.n_actions,
                            transition_samples=0)
    out["recovery_verification_seconds"] = time.perf_counter()-optimized
    out["elapsed_seconds"] = time.perf_counter()-started
    return out
