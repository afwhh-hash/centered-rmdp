"""Constrained maintenance model, reference solutions and operator checks."""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import csv
import json
from pathlib import Path

import numpy as np

from sampled.algorithms import Problem
from policy_constraints.four_action.problem import make_model, backup
from policy_constraints.proximal.solver import Oracle
from rmdp.core import value_iteration
from .methods import CrewBudget, sampled_direction, saddle_point, solve_model


MP = "Mirror-Prox"
DR = "DR-Q"
VR = "VR-DR-Q"
BASE = Path(__file__).resolve().parents[2]
CONTEXT = None


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def context():
    global CONTEXT
    if CONTEXT is None:
        mdp, policies, meta = make_model(32, .9, .1, .02, restrictions="budget")
        public = Problem.from_model(mdp)
        budget = CrewBudget(public, meta["action_cost"], meta["budget_cap"])
        reference = solve_model(public, budget, mdp.transition, np.zeros(public.states),
                                tolerance=5e-12)
        CONTEXT = mdp, policies, public, meta, reference
    return CONTEXT


def setup_audit():
    mdp, policies, public, meta, ref = context()
    budget = CrewBudget(public, meta["action_cost"], meta["budget_cap"])
    independent = backup(mdp, policies, ref.value)
    unrestricted = value_iteration(mdp, tolerance=1e-11)
    _, projected = budget.improve(unrestricted["q"])
    shortcut = solve_model(public, budget, mdp.transition, ref.value, fixed_policy=projected)
    # Compare directions off the saddle using the independently implemented Section 5 operator.
    center = ref.value + .012 * np.sin(np.arange(public.states))
    z = saddle_point(public, center, ref)
    z.x = .87 * z.x + .13 * public.prior
    z.lam *= 1.02
    z.q *= .97
    old, _, _ = Oracle(mdp, policies, center).operator(z)
    new = sampled_direction(public, center, z, mdp.transition)
    gradient_difference = max(float(np.max(np.abs(a-b))) for a,b in zip(old.blocks(),new.blocks()))
    greedy_difference = float(np.max(np.abs(independent["policy"] - ref.policy)))
    independent_bound = float(max(np.abs(independent[k] - ref.value).max()
                                  for k in ("lower","upper")) / (1-public.gamma))
    cost = meta["action_cost"]
    binding = np.flatnonzero(np.isclose(ref.policy @ cost, meta["budget_cap"], rtol=0, atol=1e-8)) + 1
    if (gradient_difference > 1e-9 or greedy_difference > 1e-8 or independent_bound > 2e-8
            or not np.array_equal(binding, np.arange(16, 33))):
        raise RuntimeError("Independent population/budget/operator validation failed")
    return dict(reference_v=ref.value.tolist(), reference_q=ref.q.tolist(), reference_policy=ref.policy.tolist(),
                unconstrained_policy=unrestricted["policy"].tolist(), unconstrained_v=unrestricted["v"].tolist(),
                costs=cost.tolist(), cap=meta["budget_cap"], actions=meta["action_names"], binding_states=binding.tolist(),
                reference_error_bound=ref.error_bound, independent_reference_bound=independent_bound,
                independent_greedy_max_diff=greedy_difference, operator_max_diff=gradient_difference,
                final_readout_only_population_loss=float(np.max(ref.value-shortcut.value)))


def score(public, scoring_budget, transition, reference, q, policy):
    evaluated = solve_model(public, scoring_budget, transition, reference.value, fixed_policy=policy)
    loss = reference.value - evaluated.value
    if loss.min() < -5e-10:
        raise RuntimeError("A feasible policy appears to exceed the population reference")
    return float(np.max(np.abs(reference.q-q))), float(np.max(np.abs(loss)))
