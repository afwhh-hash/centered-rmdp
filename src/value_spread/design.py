"""Policy-invariant two-regime Garnets and the frozen comparison design."""
from __future__ import annotations

from functools import lru_cache
import time

import numpy as np

from rmdp.comparison import initial_center
from rmdp.core import bellman
from rmdp.environments import TabularMDP


STATES, ACTIONS, BRANCHING = 50, 4, 10
GAMMA, ALPHA, RADIUS = .9, .5, .05
TARGET = 1e-3
WARM_TARGET = .1
GAPS = (0, 4, 8, 16, 24, 32)
METHODS = ("oe", "mp")
CHECK_EVERY = 50


@lru_cache(maxsize=16)
def family(seed):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(2), STATES // 2)
    destinations = np.stack([rng.permutation([0, 0, 1, 1]) for _ in range(STATES)])
    transition = np.zeros((STATES, ACTIONS, STATES))
    for s, row in enumerate(transition):
        for a, probabilities in enumerate(row):
            eligible = np.flatnonzero(groups == destinations[s, a])
            support = rng.choice(eligible, BRANCHING, replace=False)
            probabilities[support] = rng.dirichlet(np.full(BRANCHING, 2.))
    reward = rng.uniform(0., 1., (STATES, ACTIONS))
    return transition, reward, groups, destinations


def make_model(gap, seed):
    """Return a model and the evaluator-only shaping potential."""
    transition, base_reward, groups, destinations = family(seed)
    offsets = gap * ALPHA * np.array([-.5, .5])
    potential = offsets[groups]
    reward = base_reward + potential[:, None] - GAMMA * offsets[destinations]
    mdp = TabularMDP(transition, reward, GAMMA, ALPHA, RADIUS,
                    name=f"two-regime-gap{gap}-seed{seed}")
    return mdp, potential


def potential_fit_center(mdp):
    """Fit a reward potential using the nominal transition rows and rewards."""
    states = mdp.n_states
    equations = (np.eye(states)[:, None, :] - mdp.gamma * mdp.transition).reshape(-1, states)
    return np.linalg.lstsq(equations, mdp.reward.ravel(), rcond=None)[0]


def bellman_prefix(mdp, ratio, max_backups=100):
    """Charge each envelope, including the final look-ahead for the bound."""
    start = time.perf_counter()
    center = initial_center(mdp)
    if ratio is None:
        return dict(center=center, certificate=None, backups=0, calls=0,
                    elapsed_seconds=time.perf_counter() - start)
    for backups in range(max_backups + 1):
        updated, q_center = bellman(mdp, center)
        certificate = float(np.max(np.abs(updated - center)) / (1. - mdp.gamma))
        if certificate <= ratio * mdp.alpha or backups == max_backups:
            break
        center = updated
    return dict(center=center, certificate=certificate, backups=backups,
                calls=backups + 1, q_center=q_center,
                elapsed_seconds=time.perf_counter() - start)
