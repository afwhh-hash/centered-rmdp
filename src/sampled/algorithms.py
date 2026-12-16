"""Sample-only refinement algorithms for the sampled comparison.

Training receives public problem data, a sampler, and a common initialization.
The population transition matrix and evaluation reference are never arguments
to a training update. DR-Q uses Algorithm 1, and VR-DR-Q Algorithm 2, of Wang,
Si, Blanchet and Zhou (JMLR 2024), with weighted log-sum-exp in place of max.
These are regularized adaptations, with empirically selected schedules.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time

import numpy as np
from scipy.special import logsumexp

from rmdp.core import Point, aggregate, prox
from rmdp.kl import solve_kl_rows


def positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@dataclass(frozen=True)
class Problem:
    """Known information; deliberately contains no nominal transition law."""
    reward: np.ndarray
    prior: np.ndarray
    radius: np.ndarray
    gamma: float
    alpha: float

    def __post_init__(self):
        for name in ("reward", "prior", "radius"):
            array = np.array(getattr(self, name), dtype=float, copy=True)
            if array.ndim != 2 or not np.all(np.isfinite(array)):
                raise ValueError(f"Invalid {name}")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if min(self.reward.shape) < 1 or self.prior.shape != self.reward.shape or self.radius.shape != self.reward.shape:
            raise ValueError("Public arrays must have the same nonempty (S,A) shape")
        if np.any(self.prior <= 0) or not np.allclose(self.prior.sum(axis=1), 1):
            raise ValueError("The action prior must have positive probability rows")
        if np.any(self.radius < 0) or not np.isfinite(self.gamma) or not 0 < self.gamma < 1:
            raise ValueError("Invalid radius or discount")
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be nonnegative; Mirror-Prox requires alpha > 0")

    @classmethod
    def from_model(cls, model):
        return cls(model.reward, model.prior, model.radius, model.gamma, model.alpha)

    @property
    def shape(self):
        return self.reward.shape

    @property
    def rows(self):
        return self.reward.size

    @property
    def states(self):
        return self.reward.shape[0]


class PairedSampler:
    """Independent row streams, identical sample prefixes across all methods.

    Each row has its own uniform stream. Inverse-CDF sampling makes a prefix
    independent of how a method partitions it into mini/reference batches.
    Only counts leave this object. Structural zeros receive zero counts.
    """
    def __init__(self, transition, seed):
        transition = np.asarray(transition, dtype=float)
        if transition.ndim != 3 or transition.shape[0] != transition.shape[2]:
            raise ValueError("Expected a transition tensor of shape (S,A,S)")
        if not np.all(np.isfinite(transition)) or np.any(transition < 0) or not np.allclose(transition.sum(axis=2), 1):
            raise ValueError("Invalid probability rows")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.shape = transition.shape
        rows = transition.reshape(-1, transition.shape[2])
        self.__cdf = np.minimum(np.cumsum(rows / rows.sum(axis=1, keepdims=True), axis=1), 1.0)
        self.__cdf[:, -1] = 1.0
        self.__rngs = [np.random.default_rng(np.random.SeedSequence([int(seed), row]))
                       for row in range(transition.shape[0] * transition.shape[1])]
        self.__counts = np.zeros(self.shape, dtype=np.int64)
        self.samples_per_row = 0

    def draw_counts(self, count):
        count = positive_int(count, "sample count")
        result = np.zeros(self.shape, dtype=np.int64)
        flat = result.reshape(-1, self.shape[2])
        for row, rng in enumerate(self.__rngs):
            # Bound transient memory even for a large variance-reduction batch.
            remaining = count
            while remaining:
                n = min(remaining, 65536)
                outcomes = np.searchsorted(self.__cdf[row], rng.random(n), side="right")
                flat[row] += np.bincount(outcomes, minlength=self.shape[2])
                remaining -= n
        self.samples_per_row += count
        self.__counts += result
        return result

    def prefix_hash(self):
        return hashlib.sha256(self.__counts.astype("<i8", copy=False).tobytes()).hexdigest()


@dataclass
class Work:
    operator_evaluations: int = 0
    kl_row_solves: int = 0
    updates: int = 0
    completed_epochs: int = 0
    reference_batches: int = 0
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0


def soft_value(problem, q):
    q = np.asarray(q, dtype=float)
    if q.shape != problem.shape or not np.all(np.isfinite(q)):
        raise ValueError("Q must be finite and have shape (S,A)")
    if problem.alpha == 0:
        return q.max(axis=1)
    return problem.alpha * logsumexp(np.log(problem.prior) + q / problem.alpha, axis=1)


def read_policy(problem, q):
    if problem.alpha == 0:
        policy = np.zeros(problem.shape)
        policy[np.arange(problem.states), np.argmax(q, axis=1)] = 1.0
        return policy
    logits = np.log(problem.prior) + np.asarray(q) / problem.alpha
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def robust_target(problem, nominal, q, work=None):
    values = soft_value(problem, q)
    inner = solve_kl_rows(np.asarray(nominal).reshape(-1, problem.states),
                          values, problem.radius.ravel(), kappa=0.0)
    if work is not None:
        work.operator_evaluations += 1
        work.kl_row_solves += problem.rows
    return problem.reward + problem.gamma * inner.value.reshape(problem.shape)


def learning_step(gamma, index, scale):
    positive_int(index, "update index")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("stepsize scale must be positive")
    # index is one-based, as in Algorithms 1 and 2. A tuned scale is disclosed.
    return min(1.0, float(scale) / (1.0 + (1.0 - gamma) * index))


def drq_update(q, target, gamma, index, scale=1.0):
    step = learning_step(gamma, index, scale)
    return q + step * (target - q)


def vr_update(problem, q, anchor, reference_target, nominal, index, scale=1.0, work=None):
    # Both terms MUST use this same nominal batch: this is the control variate.
    direction = (robust_target(problem, nominal, q, work)
                 - robust_target(problem, nominal, anchor, work) + reference_target)
    return drq_update(q, direction, problem.gamma, index, scale)


def saddle_operator(problem, center, c, z, nominal, work=None):
    if problem.alpha <= 0:
        raise ValueError("Mirror-Prox needs positive action regularization")
    values = center + problem.alpha * np.log(z.y)
    inner = solve_kl_rows(np.asarray(nominal).reshape(-1, problem.states),
                          values, problem.radius.ravel(), kappa=0.0)
    log_m = (problem.reward - center[:, None]
             + problem.gamma * inner.value.reshape(problem.shape)) / problem.alpha
    if not np.all(np.isfinite(log_m)) or np.max(np.abs(log_m)) > 700:
        raise FloatingPointError("Unsafe lifted envelope; no clipping of the objective is allowed")
    m = np.exp(log_m)
    jac = problem.gamma * m.ravel()[:, None] * inner.probabilities / z.y[None, :]
    if work is not None:
        work.operator_evaluations += 1
        work.kl_row_solves += problem.rows
    return Point(-c + z.mu - jac.T @ z.lam.ravel(),
                 -problem.prior * z.mu[:, None] + z.lam,
                 aggregate(problem.prior, z.q) - z.y, m - z.q)


def _nominal(sampler, n):
    return sampler.draw_counts(n) / n


class TrainingState:
    def __init__(self, problem, sampler, q0):
        self.problem, self.sampler = problem, sampler
        self._q0 = np.array(q0, dtype=float, copy=True)
        soft_value(problem, self._q0)
        self.work = Work()

    def advance(self, budget):
        if budget < self.sampler.samples_per_row:
            raise ValueError("Checkpoints must increase")
        positive_int(budget, "budget")
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            self._advance(budget)
        finally:
            self.work.wall_seconds += time.perf_counter() - wall
            self.work.cpu_seconds += time.process_time() - cpu
        if not np.all(np.isfinite(self.q)):
            raise FloatingPointError("Nonfinite Q output")

    def accounting(self):
        return {**vars(self.work), "samples_per_row": self.sampler.samples_per_row,
                "transition_samples": self.sampler.samples_per_row * self.problem.rows,
                "sample_prefix_hash": self.sampler.prefix_hash()}


class DRQ(TrainingState):
    def __init__(self, problem, sampler, q0, batch_size, stepsize_scale=1.0):
        super().__init__(problem, sampler, q0)
        self.batch_size = positive_int(batch_size, "batch_size")
        learning_step(problem.gamma, 1, stepsize_scale)
        self.stepsize_scale = stepsize_scale
        self.q = self._q0.copy()

    def _advance(self, budget):
        if (budget - self.sampler.samples_per_row) % self.batch_size:
            raise ValueError("DR-Q checkpoint must fit complete batches")
        while self.sampler.samples_per_row < budget:
            nominal = _nominal(self.sampler, self.batch_size)
            target = robust_target(self.problem, nominal, self.q, self.work)
            self.q = drq_update(self.q, target, self.problem.gamma,
                                self.work.updates + 1, self.stepsize_scale)
            self.work.updates += 1


class VRDRQ(TrainingState):
    def __init__(self, problem, sampler, q0, batch_size, epoch_steps,
                 reference_batch, reference_growth=4, stepsize_scale=1.0):
        super().__init__(problem, sampler, q0)
        self.batch_size = positive_int(batch_size, "batch_size")
        self.epoch_steps = positive_int(epoch_steps, "epoch_steps")
        self.reference_batch = positive_int(reference_batch, "reference_batch")
        self.reference_growth = positive_int(reference_growth, "reference_growth")
        if self.reference_growth < 2 or self.reference_batch % self.batch_size:
            raise ValueError("Reference batches must grow and be multiples of the mini-batch")
        learning_step(problem.gamma, 1, stepsize_scale)
        self.stepsize_scale = stepsize_scale
        self._iterate = self._q0.copy()
        self.anchor = self._iterate.copy()
        self.reference_target = None
        self.pending_counts = np.zeros((*problem.shape, problem.states), dtype=np.int64)
        self.pending_samples = 0
        self.inner_steps = 0

    @property
    def q(self):
        # Algorithm 2 returns its completed outer-epoch estimate. An unfinished
        # inner loop is charged work, not a silently substituted readout.
        return self.anchor.copy()

    def _advance(self, budget):
        if (budget - self.sampler.samples_per_row) % self.batch_size:
            raise ValueError("VR-DR-Q checkpoint must fit complete mini-batches")
        while self.sampler.samples_per_row < budget:
            if self.reference_target is None:
                need = self.reference_batch - self.pending_samples
                draw = min(need, budget - self.sampler.samples_per_row)
                self.pending_counts += self.sampler.draw_counts(draw)
                self.pending_samples += draw
                if self.pending_samples < self.reference_batch:
                    break  # A partially purchased reference produces no new Q update.
                self.reference_target = robust_target(
                    self.problem, self.pending_counts / self.reference_batch, self.anchor, self.work)
                self.work.reference_batches += 1
                self.pending_counts.fill(0)
                self.pending_samples = 0
            if self.sampler.samples_per_row == budget:
                break
            nominal = _nominal(self.sampler, self.batch_size)
            self.inner_steps += 1
            self._iterate = vr_update(self.problem, self._iterate, self.anchor, self.reference_target,
                                     nominal, self.inner_steps, self.stepsize_scale, self.work)
            if not np.all(np.isfinite(self._iterate)):
                raise FloatingPointError("Nonfinite VR-DR-Q inner iterate")
            self.work.updates += 1
            if self.inner_steps == self.epoch_steps:
                self.work.completed_epochs += 1
                self.anchor = self._iterate.copy()
                self.reference_target = None
                self.reference_batch *= self.reference_growth
                self.inner_steps = 0

    def accounting(self):
        return {**super().accounting(), "pending_reference_samples_per_row": self.pending_samples,
                "next_reference_samples_per_row": self.reference_batch,
                "inner_steps_in_current_epoch": self.inner_steps}


class StochasticMP(TrainingState):
    def __init__(self, problem, sampler, warm, batch_size, eta, beta):
        q0 = warm.center[:, None] + problem.alpha * np.log(warm.point.q)
        super().__init__(problem, sampler, q0)
        if problem.alpha <= 0 or min(eta, beta) <= 0 or not np.all(np.isfinite([eta, beta])):
            raise ValueError("Invalid Mirror-Prox parameters")
        self.batch_size = positive_int(batch_size, "batch_size")
        self.center, self.c = warm.center.copy(), warm.c.copy()
        self.domain = warm.domain
        self.z = warm.point.copy()
        self.eta, self.beta = eta, beta
        self.total = self.z.scaled(0)

    @property
    def q(self):
        average = self.total.scaled(1 / self.work.updates) if self.work.updates else self.z
        return self.center[:, None] + self.problem.alpha * np.log(average.q)

    def _advance(self, budget):
        if (budget - self.sampler.samples_per_row) % (2 * self.batch_size):
            raise ValueError("Mirror-Prox checkpoint must fit both fresh batches")
        while self.sampler.samples_per_row < budget:
            first = _nominal(self.sampler, self.batch_size)
            f = saddle_operator(self.problem, self.center, self.c, self.z, first, self.work)
            predictor = prox(self.z, f, self.domain, self.eta, self.beta)
            second = _nominal(self.sampler, self.batch_size)
            g = saddle_operator(self.problem, self.center, self.c, predictor, second, self.work)
            # Both prox calls are based at z, and the predictor is averaged.
            self.z = prox(self.z, g, self.domain, self.eta, self.beta)
            if not self.domain.contains(self.z) or not self.domain.contains(predictor):
                raise FloatingPointError("Mirror-Prox left the certified domain")
            self.total = self.total.plus(predictor)
            self.work.updates += 1


def make_trainer(method, problem, sampler, warm, parameters):
    q0 = warm.center[:, None] + problem.alpha * np.log(warm.point.q)
    if method == "stochastic_mp":
        return StochasticMP(problem, sampler, warm, **parameters)
    if method == "drq":
        return DRQ(problem, sampler, q0, **parameters)
    if method == "vr_drq":
        return VRDRQ(problem, sampler, q0, **parameters)
    raise ValueError(f"Unknown method: {method}")
