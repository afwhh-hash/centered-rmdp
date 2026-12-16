"""Sample-only constrained refinements for the four-action maintenance experiment."""
from dataclasses import dataclass

import numpy as np
from scipy.special import xlogy

from sampled.algorithms import drq_update
from policy_constraints.proximal.projection import Projector
from policy_constraints.proximal.solver import Domain, Point
from rmdp.kl import solve_kl_rows


class CrewBudget:
    """Exact regularized improvement for one known expected-cost limit per state."""

    def __init__(self, problem, costs, limit):
        self.problem = problem
        self.costs = np.asarray(costs, dtype=float)
        self.limit = float(limit)
        self.log_prior = np.log(problem.prior)
        self.max_violation = 0.0
        if self.costs.shape != (problem.shape[1],) or not (
            self.costs.min() < limit < self.costs.max()
        ):
            raise ValueError("Expected an interior crew limit and one cost per action")

    def check(self, policy):
        if (not np.all(np.isfinite(policy)) or policy.min() < 0
                or np.max(np.abs(policy.sum(1) - 1)) > 1e-10):
            raise FloatingPointError("Invalid normalized policy")
        excess = float(np.maximum(policy @ self.costs - self.limit, 0).max())
        self.max_violation = max(self.max_violation, excess)
        if excess > 1e-9:
            raise FloatingPointError(f"Policy exceeds crew limit by {excess}")

    def improve(self, q):
        scores = self.log_prior + q / self.problem.alpha

        def tilt(logits):
            weights = np.exp(logits - logits.max(1, keepdims=True))
            return weights / weights.sum(1, keepdims=True)

        policy = tilt(scores)
        active = policy @ self.costs > self.limit
        if active.any():
            logits = scores[active]
            hi = np.ones(len(logits))
            while True:
                outside = tilt(logits - hi[:, None] * self.costs) @ self.costs > self.limit
                if not outside.any():
                    break
                hi[outside] *= 2
                if not np.all(np.isfinite(hi)):
                    raise FloatingPointError("Cannot bracket the crew price")
            lo = np.zeros_like(hi)
            # Keep the feasible endpoint of each state's scalar dual solve.
            for _ in range(43):
                mid = (hi + lo) / 2
                outside = tilt(logits - mid[:, None] * self.costs) @ self.costs > self.limit
                lo = np.where(outside, mid, lo)
                hi = np.where(outside, hi, mid)
            policy[active] = tilt(logits - hi[:, None] * self.costs)
        self.check(policy)
        return regularized_value(self.problem, policy, q), policy


def regularized_value(problem, policy, q):
    entropy = np.sum(xlogy(policy, policy / problem.prior), axis=1)
    return np.sum(policy * q, axis=1) - problem.alpha * entropy


def transition_backup(problem, nominal, values):
    nature = solve_kl_rows(nominal.reshape(-1, problem.states), values, problem.radius.ravel())
    q = problem.reward + problem.gamma * nature.value.reshape(problem.shape)
    return q, nature.probabilities.reshape(nominal.shape)


@dataclass
class Solution:
    value: np.ndarray
    q: np.ndarray
    policy: np.ndarray
    nature: np.ndarray
    error_bound: float
    backups: int


def solve_model(problem, budget, nominal, initial, fixed_policy=None, tolerance=2e-11):
    """Residual-checked robust Bellman solve, with a common-level correction."""
    value = initial.copy()
    for iteration in range(1, 801):
        q, nature = transition_backup(problem, nominal, value)
        if fixed_policy is None:
            next_value, policy = budget.improve(q)
        else:
            policy = fixed_policy
            next_value = regularized_value(problem, policy, q)
        residual = next_value - value
        bound = np.max(np.abs(residual)) / (1 - problem.gamma)
        if bound <= tolerance:
            return Solution(value, q, policy, nature, float(bound), iteration)
        level = (residual.max() + residual.min()) / 2
        value = next_value + problem.gamma * level / (1 - problem.gamma)
    raise RuntimeError("Bellman calculation did not reach the scoring tolerance")


def saddle_point(problem, center, solution):
    mass = np.exp((solution.value - center) / problem.alpha)
    lifted_q = np.exp((solution.q - center[:, None]) / problem.alpha)
    mixed = np.einsum("sa,saj->sj", solution.policy, solution.nature)
    flow = np.linalg.solve(np.eye(problem.states) - problem.gamma * mixed.T,
                           (1 - problem.gamma) * mass)
    return Point(mass[:, None] * solution.policy, lifted_q,
                 flow[:, None] * solution.policy / lifted_q, flow / mass)


class PublicDomain(Domain):
    """Compact MP boxes from known rewards and a feasible prior. No transition data."""

    def __init__(self, problem, budget, center, margin=0.1):
        if np.any(problem.prior @ budget.costs >= budget.limit):
            raise ValueError("This domain uses the strictly feasible prior as its witness")
        # The feasible prior pays zero KL cost. Every optimal value lies between
        # these two reward bounds for any nominal transition kernel.
        lower = problem.reward.min() / (1 - problem.gamma)
        upper = problem.reward.max() / (1 - problem.gamma)
        self.mass_lo = np.exp((lower - center) / problem.alpha - margin)
        self.mass_hi = np.exp((upper - center) / problem.alpha + margin)
        qlo_log = (problem.reward + problem.gamma * lower - center[:, None]) / problem.alpha - margin
        self.qlo = np.exp(qlo_log)
        self.qhi = np.exp((problem.reward + problem.gamma * upper - center[:, None]) / problem.alpha + margin)
        prior = problem.prior
        # Appendix E's coordinate bound, using the feasible action prior.
        self.D = np.log(self.mass_hi) - np.sum(prior * qlo_log, axis=1)
        binary_entropy = -xlogy(prior, prior) - xlogy(1 - prior, 1 - prior)
        self.xlo = 0.5 * self.mass_lo[:, None] * np.exp(-(self.D[:, None] + binary_entropy) / prior)
        if np.any(self.xlo <= 0) or not np.all(np.isfinite(self.qhi)):
            raise FloatingPointError("Unrepresentable mass or Q bounds")
        S, A = problem.shape
        self.H = np.broadcast_to(budget.costs - budget.limit, (S, 1, A)).copy()
        normals = np.concatenate((-np.broadcast_to(np.eye(A), (S,A,A)), np.ones((S,1,A)),
                                  -np.ones((S,1,A)), self.H), axis=1)
        rhs = np.column_stack((-self.xlo, self.mass_hi, -self.mass_lo, np.zeros(S)))
        self.projector = Projector(normals, rhs, prior, [A + 2])
        # c_s=1-gamma, so the sum of the discounted flow is <= S max(y).
        max_flow = S * self.mass_hi.max()
        self.lambda_cap = max_flow / self.qlo + 1
        self.tau_cap = max_flow / self.mass_lo + 1
        self.q_clips = self.dual_clips = 0


def sampled_direction(problem, center, z, nominal):
    mass = z.y
    v = center + problem.alpha * np.log(mass)
    q_value, nature = transition_backup(problem, nominal, v)
    envelope = np.exp((q_value - center[:, None]) / problem.alpha)
    jac_dual = problem.gamma * np.einsum("sa,saj->j", envelope * z.lam, nature) / mass
    log_ratio = np.log(z.x) - np.log(problem.prior) - np.log(z.q)
    return Point((-(1 - problem.gamma) - jac_dual)[:, None] + z.tau[:, None] * (1 + log_ratio),
                 z.lam - z.tau[:, None] * z.x / z.q, envelope - z.q,
                 -np.sum(z.x * log_ratio, axis=1))


class MirrorProx:
    def __init__(self, problem, budget, initial, config):
        self.problem, self.budget = problem, budget
        self.center = initial.value.copy()
        self.domain = PublicDomain(problem, budget, self.center)
        self.z = saddle_point(problem, self.center, initial)
        if not self.domain.contains(self.z):
            raise ValueError("Common initializer is outside the MP domain")
        self.average = self.z.copy()
        self.n = config["batch"]
        self.steps = (config["mass_step"], config["q_step"], config["dual_step"])
        self.updates = 0
        self.calls = 0

    def advance(self, sampler, count):
        if count % (2 * self.n):
            raise ValueError("Checkpoint splits an MP update")
        for _ in range(count // (2 * self.n)):
            def direction(z):
                return sampled_direction(self.problem, self.center, z, sampler.draw_counts(self.n) / self.n)

            predictor, _ = self.domain.prox(self.z, direction(self.z), *self.steps)
            self.z, _ = self.domain.prox(self.z, direction(predictor), *self.steps)
            self.budget.check(predictor.x / predictor.y[:, None])
            self.budget.check(self.z.x / self.z.y[:, None])
            self.updates += 1
            self.calls += 2
            self.average = self.average.mixed(predictor, 1 / self.updates)

    def read(self):
        z = self.average
        policy = z.x / z.y[:, None]
        self.budget.check(policy)
        return self.center[:, None] + self.problem.alpha * np.log(z.q), policy


class DRQ:
    def __init__(self, problem, budget, initial, config):
        self.problem, self.budget, self.config = problem, budget, config
        self.q = initial.q.copy()
        self.calls = self.updates = 0

    def advance(self, sampler, count):
        n = self.config["batch"]
        if count % n:
            raise ValueError("Checkpoint splits a DR-Q update")
        for _ in range(count // n):
            v, _ = self.budget.improve(self.q)
            target, _ = transition_backup(self.problem, sampler.draw_counts(n) / n, v)
            self.updates += 1
            self.calls += 1
            self.q = drq_update(self.q, target, self.problem.gamma, self.updates, self.config["scale"])

    def read(self):
        return self.q, self.budget.improve(self.q)[1]


class VarianceReducedDRQ(DRQ):
    """Each checkpoint ends a complete epoch; the projected anchor value is cached."""
    def advance(self, sampler, count):
        n = self.config["batch"]
        steps = self.config["epoch_steps"]
        reference_n = count - n * steps
        if reference_n <= 0:
            raise ValueError("Epoch budget must include a reference batch")
        anchor, _ = self.budget.improve(self.q)
        reference, _ = transition_backup(self.problem, sampler.draw_counts(reference_n) / reference_n, anchor)
        self.calls += 1
        for k in range(1, steps + 1):
            nominal = sampler.draw_counts(n) / n
            v, _ = self.budget.improve(self.q)
            current, _ = transition_backup(self.problem, nominal, v)
            centered, _ = transition_backup(self.problem, nominal, anchor)
            self.q = drq_update(self.q, current - centered + reference, self.problem.gamma, k,
                                self.config["scale"])
            self.updates += 1
            self.calls += 2


class PooledVI:
    def __init__(self, problem, budget, initial, pilot_counts):
        self.problem, self.budget, self.solution = problem, budget, initial
        self.counts = pilot_counts.copy()
        self.calls = self.updates = 0

    def advance(self, sampler, count):
        self.counts += sampler.draw_counts(count)
        nominal = self.counts / self.counts.sum(2, keepdims=True)
        self.solution = solve_model(self.problem, self.budget, nominal, self.solution.value)
        self.calls += self.solution.backups
        self.updates += 1

    def read(self):
        return self.solution.q, self.solution.policy
