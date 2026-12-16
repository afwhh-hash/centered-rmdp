"""Inverse-Bellman Garnets with balanced value-group transition mass."""
from __future__ import annotations

from dataclasses import asdict
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp, xlogy

from rmdp.comparison import selected_reference_saddle
from rmdp.core import Point, SaddleOracle, build_domain, reset_dual, value_iteration
from rmdp.environments import TabularMDP
from rmdp.kl import solve_kl_rows
from rmdp.solvers import WarmStartConfig, WarmStartResult
from ..algorithms import Problem, read_policy, robust_target, soft_value
from ..design import canonical_hash
from ..run import population_metrics


EPSILON_C, XI, RHO, T0, ZETA = .02, .02, .5, 1., .005


def binary_kl(q):
    return xlogy(q, 2*q) + xlogy(1-q, 2*(1-q))


def case_config(states, radius, branching=None):
    if states not in (25, 30, 50) or radius not in (.002, .01):
        raise ValueError("Supported sizes are S=25/30/50 and delta=.002/.01")
    default_branching = 4 if states in (25, 30) else 10
    branching = default_branching if branching is None else branching
    if not isinstance(branching, int) or isinstance(branching, bool) or not 2 <= branching <= 2*(states//2):
        raise ValueError("Support must fit two nonempty value groups")
    suffix = "" if branching == default_branching else f"-b{branching}"
    return {"id": f"floor-s{states}{suffix}-d{str(radius).replace('.', 'p')}",
            "family": "temperature_floor_garnet", "states": states,
            "actions": 4, "branching": branching,
            "gamma": .8, "alpha": .5, "radius": radius}


def _rng(seed, states, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, states, stream]))


def construct(case, model_seed):
    """Generator/evaluator information is kept separate from the public Problem."""
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    s, a, b = case["states"], case["actions"], case["branching"]
    if case != case_config(s, case["radius"], b):
        raise ValueError("Case differs from the requested construction")
    low = np.arange(s//2)
    high = np.arange(s//2, s)
    support_rng = _rng(model_seed, s, 0)
    transition = np.zeros((s, a, s))
    for row in transition.reshape(-1, s):
        nlow = b//2 + (int(support_rng.integers(2)) if b % 2 else 0)
        low_successors = support_rng.choice(low, nlow, replace=False)
        high_successors = support_rng.choice(high, b-nlow, replace=False)
        row[low_successors] = .5/nlow
        row[high_successors] = .5/(b-nlow)
    value_rng = _rng(model_seed, s, 1)
    vbar = np.r_[value_rng.uniform(2.10, 2.15, len(low)),
                 value_rng.uniform(2.75, 2.80, len(high))]
    logits = _rng(model_seed, s, 2).uniform(-.025, .025, (s, a))
    prior = np.full((s, a), 1/a)
    ell = case["alpha"] * logsumexp(np.log(prior) + logits/case["alpha"], axis=1)
    qbar = vbar[:, None] + logits - ell[:, None]
    inner = solve_kl_rows(transition.reshape(-1, s), vbar, case["radius"])
    reward = qbar - case["gamma"] * inner.value.reshape(s, a)
    model = TabularMDP(transition, reward, gamma=case["gamma"], alpha=case["alpha"],
        radius=case["radius"], prior=prior, name=case["id"]+f"-seed{model_seed}",
        metadata={"family": "structured Garnet with balanced low/high supports",
            "inverse_bellman_rewards": True, "model_seed": model_seed,
            "probability_distribution": "uniform on selected support; half mass in each group" if b % 2 == 0 else "half mass in each group; uniform within group; larger group chosen independently per row",
            "reward_changes_with_radius": True})
    generation = {"wall_seconds": time.perf_counter()-start_wall,
        "cpu_seconds": time.process_time()-start_cpu, "oracle_calls": 1,
        "exact_kl_row_solves": s*a}
    return model, {"v": vbar, "q": qbar, "policy": read_policy(Problem.from_model(model), qbar)}, low, high, generation


def prepare(case, model_seed, independent_vi=True):
    model, reference, low, high, generation = construct(case, model_seed)
    s, a = model.reward.shape
    problem = Problem.from_model(model)
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    errors = _rng(model_seed, s, 3).uniform(-EPSILON_C, EPSILON_C, s)
    center = reference["v"] + errors
    oracle = SaddleOracle(model, center)
    m_c, _ = oracle.envelope(np.ones(s))
    qc = center[:, None] + model.alpha * np.log(m_c)
    domain = build_domain(oracle, EPSILON_C, XI, RHO)
    signs_rng = _rng(model_seed, s, 4)
    signs = np.array([signs_rng.permutation([1., 1., -1., -1.]) for _ in range(s)])
    k = model.gamma*EPSILON_C/model.alpha + XI
    point = Point(np.ones(s), m_c*np.exp(.9*k*signs), np.zeros(s), np.zeros((s, a)))
    point = reset_dual(oracle, point, domain)
    cfg = WarmStartConfig(max_iterations=1, center_tolerance=EPSILON_C, xi=XI, rho=RHO)
    init_wall, init_cpu = time.perf_counter()-start_wall, time.process_time()-start_cpu
    warm = WarmStartResult(center, EPSILON_C, domain, point, oracle.c.copy(), 0, [], [],
        {"operator_calls": 0, "envelope_calls": oracle.envelope_calls, "transition_samples": 0},
        True, init_wall, cfg)
    setup = {"strategy": "supplied inexact center certificate and signed action initialization",
        "bellman_updates": 0, "oe_updates": 0,
        "setup_oracle_calls": generation["oracle_calls"] + oracle.envelope_calls,
        "setup_wall_seconds": generation["wall_seconds"] + init_wall,
        "setup_cpu_seconds": generation["cpu_seconds"] + init_cpu,
        "generation": generation,
        "algorithmic_initialization": {"wall_seconds": init_wall, "cpu_seconds": init_cpu,
            "oracle_calls": oracle.envelope_calls, "exact_kl_row_solves": oracle.envelope_calls*s*a},
        "cost_convention": "Charge generation plus the complete shared algorithmic initialization to each arm; validation and metrics are evaluation only"}
    qinit = center[:, None] + model.alpha*np.log(point.q)
    evaluation_start = time.perf_counter()
    initial_metrics, _ = population_metrics(model, problem, reference, qinit)
    qc_metrics, _ = population_metrics(model, problem, reference, qc)
    validation = validate(model, warm, reference, qc, signs, low, high, independent_vi)
    metadata = {"case": case, "model_seed": model_seed, "initial_metrics": initial_metrics,
        "setup_qc_metrics": qc_metrics, "setup": setup, "warm_config": asdict(cfg),
        "setup_exact_kl_row_solves": setup["setup_oracle_calls"]*s*a,
        "domain": {"certificate": EPSILON_C, "y_lower": domain.y_lower,
                   "y_upper": domain.y_upper, "dual_bound": domain.dual_bound},
        "validation": validation, "evaluation_only_seconds": time.perf_counter()-evaluation_start,
        "population_hash": canonical_hash({"transition": model.transition.tolist(), "reward": model.reward.tolist(),
                                            "radius": model.radius.tolist(), "prior": model.prior.tolist()}),
        "initialization_hash": canonical_hash({"center": center.tolist(),
                    **{key: value.tolist() for key, value in zip(("y", "q", "mu", "lam"), point.blocks())}}),
        "scope": "conditional stochastic refinement; constructed solution and population used only in generator, supplied setup, and evaluator"}
    extras = {"qc": qc, "qinit": qinit, "signs": signs, "low": low, "high": high,
              "center_error": errors}
    return model, warm, reference, metadata, extras


def validate(model, warm, reference, qc, signs, low, high, independent_vi=True):
    """Analytic box certificate plus numerical identities; no training updates."""
    p = model.transition
    s, a = model.reward.shape
    b = int(np.count_nonzero(p[0, 0]))
    low_counts = np.count_nonzero(p[:, :, low], axis=2)
    high_counts = np.count_nonzero(p[:, :, high], axis=2)
    problem = Problem.from_model(model)
    d = warm.domain
    qinit = warm.center[:, None] + model.alpha*np.log(warm.point.q)
    q_error = qinit-reference["q"]
    q_delta = brentq(lambda q: binary_kl(q)-float(model.radius[0, 0]), .5, 1-1e-14, xtol=1e-14)
    lower_reward = 2.05-model.gamma*(2.15+.65*(1-q_delta))
    upper_reward = 2.85-model.gamma*(2.10+.65*(1-q_delta))
    value_lower = warm.center+model.alpha*np.log(d.y_lower)
    value_upper = warm.center+model.alpha*np.log(d.y_upper)
    guaranteed_separation = float(value_lower[high].min()-value_upper[low].max())
    h = float(binary_kl(expit(.5/T0)))
    optimal = selected_reference_saddle(model, warm.center, warm.c, reference)
    center_inner = solve_kl_rows(p.reshape(-1, s), warm.center, model.radius.ravel())
    corner = np.where(np.arange(s) < s//2, value_upper, value_lower)
    corner_inner = solve_kl_rows(p.reshape(-1, s), corner, model.radius.ravel())
    checks = {
        "probability_rows": bool(np.allclose(p.sum(axis=2), 1)),
        "support_cardinality": bool(np.all(np.count_nonzero(p, axis=2) == b)),
        "balanced_low_high_mass": bool(np.allclose(p[:, :, low].sum(axis=2), .5) and np.allclose(p[:, :, high].sum(axis=2), .5)),
        "balanced_support_cardinalities": bool(np.all(np.abs(low_counts-high_counts) <= 1)),
        "uniform_within_value_group": bool(np.allclose(np.where(p[:, :, low] > 0, p[:, :, low], .5/low_counts[:, :, None]), .5/low_counts[:, :, None]) and np.allclose(np.where(p[:, :, high] > 0, p[:, :, high], .5/high_counts[:, :, None]), .5/high_counts[:, :, None])),
        "uniform_on_support_if_even_branching": bool(b % 2 or np.allclose(p[p > 0], 1/b)),
        "rewards_in_unit_interval": bool(model.reward.min() >= 0 and model.reward.max() <= 1),
        "reward_bounds": bool(model.reward.min() >= lower_reward-1e-10 and model.reward.max() <= upper_reward+1e-10),
        "bellman_q_identity": bool(np.max(np.abs(robust_target(problem, p, reference["q"])-reference["q"])) < 1e-10),
        "bellman_state_identity": bool(np.max(np.abs(soft_value(problem, reference["q"])-reference["v"])) < 1e-12),
        "center_certificate": bool(np.max(np.abs(warm.center-reference["v"])) <= EPSILON_C+1e-13),
        "q_c_center_bound": bool(np.max(np.abs(qc-reference["q"])) <= model.gamma*EPSILON_C+1e-12),
        "initial_point_in_full_domain": bool(d.contains(warm.point)),
        "reference_saddle_in_full_domain": bool(d.contains(optimal, atol=1e-9)),
        "reference_y_strict_interior": bool(np.all(optimal.y > d.y_lower) and np.all(optimal.y < d.y_upper)),
        "initial_q_strict_interior": bool(np.all(warm.point.q > d.q_lower) and np.all(warm.point.q < d.q_upper)),
        "two_positive_two_negative_signs": bool(np.all(np.sum(signs > 0, axis=1) == 2) and np.all(np.sum(signs < 0, axis=1) == 2)),
        "signed_initial_errors": bool(np.min(q_error[signs > 0]) >= .0074-1e-12 and np.max(q_error[signs < 0]) <= -.0074+1e-12),
        "absolute_initial_error": bool(np.max(np.abs(q_error)) <= .0394+1e-12),
        "initial_policy_differs": bool(np.all(np.max(np.abs(read_policy(problem, qinit)-reference["policy"]), axis=1) > 1e-7)),
        "low_query_band": bool(value_lower[low].min() >= 2.05-1e-12 and value_upper[low].max() <= 2.20+1e-12),
        "high_query_band": bool(value_lower[high].min() >= 2.70-1e-12 and value_upper[high].max() <= 2.85+1e-12),
        "uniform_group_separation": bool(guaranteed_separation >= .5-1e-12),
        "global_value_span": bool(value_upper.max()-value_lower.min() <= .8+1e-12),
        "analytic_temperature_margin": bool(h > float(model.radius.max())+2*ZETA),
        "population_center_temperature": bool(center_inner.temperature.min() > T0),
        "compressed_corner_temperature": bool(corner_inner.temperature.min() > T0)}
    vi_certificate = None
    if independent_vi:
        vi = value_iteration(model, tolerance=1e-10)
        vi_certificate = vi["certificate"]
        checks["independent_value_iteration"] = bool(np.max(np.abs(vi["q"]-reference["q"])) < 2e-10)
    if not all(checks.values()):
        raise ValueError("Construction validation failed: " + ", ".join(k for k, v in checks.items() if not v))
    return {"checks": checks, "all_passed": True,
        "uniform_temperature_certificate": {"t0": T0, "zeta": ZETA, "group_gap_bound": .5,
            "actual_box_group_gap": guaranteed_separation, "H_t0_lower_bound": h,
            "required_margin": float(model.radius.max())+2*ZETA,
            "slack": h-float(model.radius.max())-2*ZETA,
            "optimal_temperature_lower_bound": float(.5/np.log(q_delta/(1-q_delta))),
            "population_only_no_empirical_floor": True},
        "center_minimum_optimal_temperature": float(center_inner.temperature.min()),
        "compressed_band_corner_minimum_temperature": float(corner_inner.temperature.min()),
        "rewards": {"min": float(model.reward.min()), "max": float(model.reward.max()),
                    "analytic_lower": float(lower_reward), "analytic_upper": float(upper_reward)},
        "initial_signed_error_min_positive": float(q_error[signs > 0].min()),
        "initial_signed_error_max_negative": float(q_error[signs < 0].max()),
        "initial_q_error": float(np.max(np.abs(q_error))),
        "independent_vi_certificate": vi_certificate,
        "minimum_positive_nominal_probability": float(p[p > 0].min()),
        "published_radius_inequality": bool(model.radius.max() < p[p > 0].min()/24),
        "published_theorem_asserted_for_regularized_adaptation": False}
