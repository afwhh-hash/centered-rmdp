"""Paired random models for recentering."""
import numpy as np
from .environments import TabularMDP, make_garnet
from .capped_warm_start import BoxCaps

INACTIVE_GUARDS = BoxCaps(1e-280, 1e280, 1e280)


def make_model(cell, seed):
    """Pair rewards across connectivity and pair full models across alpha.

    Transition rows use the existing uniform-support/Dirichlet Garnet sampler.
    A separate reward stream prevents changing B from changing the rewards.
    Both streams are independent of gamma, alpha, and the development split.
    """
    base = make_garnet(cell['states'], cell['actions'], cell['branching'], seed,
                       cell['gamma'], cell['alpha'], cell['radius'])
    reward_rng = np.random.default_rng(np.random.SeedSequence(
        [seed, cell['states'], cell['actions'], 137912]))
    reward = reward_rng.uniform(0., 1., size=base.reward.shape)
    return TabularMDP(base.transition, reward, base.gamma, base.alpha,
                      base.radius, base.prior, base.name,
                      {**base.metadata, 'connectivity': cell['connectivity'],
                       'cell_id': cell['cell_id'], 'reward_stream': 137912,
                       'reward_pairing': 'same S, A and seed across B and alpha'})
