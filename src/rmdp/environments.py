"""Validated tabular models and reproducible benchmark environments.

All environments use the paper's state/action reward convention ``r[s, a]``.
Frozen Lake's reward on entering the goal is represented by a goal payout and
an additional absorbing sink; see :func:`make_frozen_lake` for the timing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@dataclass
class TabularMDP:
    """A finite discounted model with rectangular transition uncertainty.

    ``transition[s, a, t]`` is the nominal probability of next state ``t``.
    ``radius[s, a]`` is the transition ambiguity radius, and ``prior[s, a]``
    is the strictly positive reference policy for KL policy regularization.
    Input arrays are copied, so construction does not alias caller arrays.
    """

    transition: np.ndarray
    reward: np.ndarray
    gamma: float = 0.6
    alpha: float = 1.0
    radius: float | np.ndarray = 0.05
    prior: np.ndarray | None = None
    name: str = "tabular"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.transition = np.array(self.transition, dtype=np.float64, copy=True)
        if self.transition.ndim != 3:
            raise ValueError("transition must have shape (n_states, n_actions, n_states)")
        n_states, n_actions, n_next = self.transition.shape
        if n_states < 1 or n_actions < 1 or n_next != n_states:
            raise ValueError("transition must have shape (S, A, S) with S, A positive")
        if not np.all(np.isfinite(self.transition)) or np.any(self.transition < 0):
            raise ValueError("transition must contain finite, nonnegative probabilities")
        if not np.allclose(self.transition.sum(axis=-1), 1.0, atol=1e-12, rtol=1e-12):
            raise ValueError("each transition row must sum to one")

        self.reward = np.array(self.reward, dtype=np.float64, copy=True)
        if self.reward.shape != (n_states, n_actions):
            raise ValueError("reward must have shape (n_states, n_actions)")
        if not np.all(np.isfinite(self.reward)):
            raise ValueError("reward must contain finite values")

        self.gamma = float(self.gamma)
        self.alpha = float(self.alpha)
        if not np.isfinite(self.gamma) or not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must satisfy 0 < gamma < 1")
        if not np.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError("alpha must be finite and strictly positive")

        try:
            self.radius = np.broadcast_to(
                np.asarray(self.radius, dtype=np.float64), (n_states, n_actions)
            ).copy()
        except ValueError as exc:
            raise ValueError("radius must broadcast to (n_states, n_actions)") from exc
        if not np.all(np.isfinite(self.radius)) or np.any(self.radius < 0.0):
            raise ValueError("radius must contain finite, nonnegative values")

        if self.prior is None:
            self.prior = np.full((n_states, n_actions), 1.0 / n_actions)
        else:
            self.prior = np.array(self.prior, dtype=np.float64, copy=True)
        if self.prior.shape != (n_states, n_actions):
            raise ValueError("prior must have shape (n_states, n_actions)")
        if not np.all(np.isfinite(self.prior)) or np.any(self.prior <= 0.0):
            raise ValueError("prior must contain finite, strictly positive probabilities")
        if not np.allclose(self.prior.sum(axis=-1), 1.0, atol=1e-12, rtol=1e-12):
            raise ValueError("each prior row must sum to one")
        self.metadata = dict(self.metadata)

    @property
    def n_states(self) -> int:
        return self.transition.shape[0]

    @property
    def n_actions(self) -> int:
        return self.transition.shape[1]

    def generative_counts(
        self, batch_size: int, rng: np.random.Generator | int | None = None
    ) -> np.ndarray:
        """Draw ``batch_size`` next-state samples independently for every row.

        Returns integer counts with shape ``(S, A, S)``. Structurally impossible
        transitions retain exact zero counts; no smoothing or pseudocounts are
        introduced. Passing a Generator advances that Generator's state.
        """
        batch_size = _positive_integer(batch_size, "batch_size")
        rng = np.random.default_rng(rng)
        counts = np.zeros(self.transition.shape, dtype=np.int64)
        for state in range(self.n_states):
            for action in range(self.n_actions):
                support = np.flatnonzero(self.transition[state, action])
                probabilities = self.transition[state, action, support]
                counts[state, action, support] = rng.multinomial(
                    batch_size, probabilities / probabilities.sum()
                )
        return counts

    def sample_nominal(
        self, batch_size: int, rng: np.random.Generator | int | None = None
    ) -> np.ndarray:
        """Return the empirical transition tensor from a generative batch."""
        return self.generative_counts(batch_size, rng) / batch_size


def make_garnet(
    n_states: int = 8,
    n_actions: int = 3,
    branching: int = 3,
    seed: int = 0,
    gamma: float = 0.6,
    alpha: float = 1.0,
    radius: float | np.ndarray = 0.05,
    reward_scale: float = 1.0,
) -> TabularMDP:
    """Generate a random sparse GARNET-style discounted MDP.

    Each state/action row independently selects ``branching`` distinct next
    states uniformly without replacement and assigns Dirichlet(1, ..., 1)
    probabilities. Rewards are independent Uniform[0, reward_scale) draws.
    Self transitions are allowed. This is a documented GARNET-style variant,
    rather than an attempt to reproduce a particular published random seed.
    """
    n_states = _positive_integer(n_states, "n_states")
    n_actions = _positive_integer(n_actions, "n_actions")
    branching = _positive_integer(branching, "branching")
    if branching > n_states:
        raise ValueError("branching cannot exceed n_states")
    reward_scale = float(reward_scale)
    if not np.isfinite(reward_scale) or reward_scale < 0.0:
        raise ValueError("reward_scale must be finite and nonnegative")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be a nonnegative integer")
    if seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    transition = np.zeros((n_states, n_actions, n_states))
    for state in range(n_states):
        for action in range(n_actions):
            support = rng.choice(n_states, size=branching, replace=False)
            transition[state, action, support] = rng.dirichlet(np.ones(branching))
    reward = rng.uniform(0.0, reward_scale, size=(n_states, n_actions))
    return TabularMDP(
        transition=transition,
        reward=reward,
        gamma=gamma,
        alpha=alpha,
        radius=radius,
        name=f"garnet-S{n_states}-A{n_actions}-B{branching}-seed{int(seed)}",
        metadata={
            "family": "garnet",
            "n_states": n_states,
            "n_actions": n_actions,
            "branching": branching,
            "seed": int(seed),
            "reward_scale": reward_scale,
            "support_distribution": "uniform without replacement, independently per (s,a)",
            "probability_distribution": "Dirichlet(1,...,1) on selected support",
            "reward_distribution": "independent Uniform[0,reward_scale) per (s,a)",
            "self_transitions_allowed": True,
        },
    )


FROZEN_LAKE_MAPS = {
    "4x4": ("SFFF", "FHFH", "FFFH", "HFFG"),
    "8x8": (
        "SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF",
        "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG",
    ),
}


def make_frozen_lake(
    map_name: str = "4x4",
    gamma: float = 0.6,
    alpha: float = 1.0,
    radius: float | np.ndarray = 0.05,
    is_slippery: bool = True,
    desc: Sequence[str] | None = None,
) -> TabularMDP:
    """Build robust Frozen Lake with canonical discounted goal-entry returns.

    Actions are LEFT=0, DOWN=1, RIGHT=2, UP=3. Slippery actions move in the
    intended direction or either perpendicular direction with probability 1/3.
    Moves beyond the grid stay in place; coinciding outcomes are merged.

    A grid with N cells has N+1 states. Transient states receive zero reward.
    Goal actions pay 1/gamma and transition deterministically to the extra sink,
    which has zero reward forever. Thus a transition into the goal at time t
    produces discounted reward gamma**(t+1)/gamma = gamma**t, exactly the
    ordinary Frozen Lake entry reward when starting outside the goal. Holes
    are absorbing with zero reward. Goal, hole, and sink transition laws have
    radius zero. The model is infinite horizon and has no time-limit wrapper.

    ``desc`` can supply a rectangular sequence of strings using S/F/H/G, with
    exactly one start and one goal; otherwise ``map_name`` selects 4x4 or 8x8.
    """
    if desc is None:
        if map_name not in FROZEN_LAKE_MAPS:
            raise ValueError(f"unknown map_name {map_name!r}; expected '4x4' or '8x8'")
        rows = FROZEN_LAKE_MAPS[map_name]
        selected_map_name = map_name
    else:
        if isinstance(desc, (str, bytes)):
            raise ValueError("desc must be a sequence of row strings")
        rows = tuple(desc)
        selected_map_name = "custom"
    if not rows or not all(isinstance(row, str) and row for row in rows):
        raise ValueError("desc must contain nonempty row strings")
    if len({len(row) for row in rows}) != 1:
        raise ValueError("desc must be rectangular")
    cells = "".join(rows)
    if set(cells) - set("SFHG") or cells.count("S") != 1 or cells.count("G") != 1:
        raise ValueError("desc must use S/F/H/G with exactly one S and one G")
    if not isinstance(is_slippery, (bool, np.bool_)):
        raise ValueError("is_slippery must be a boolean")
    gamma = float(gamma)
    if not np.isfinite(gamma) or not 0.0 < gamma < 1.0:
        raise ValueError("gamma must satisfy 0 < gamma < 1")

    height, width = len(rows), len(rows[0])
    n_grid = height * width
    sink = n_grid
    transition = np.zeros((n_grid + 1, 4, n_grid + 1))
    reward = np.zeros((n_grid + 1, 4))
    deltas = ((0, -1), (1, 0), (0, 1), (-1, 0))
    goal = cells.index("G")
    holes = [state for state, cell in enumerate(cells) if cell == "H"]
    for state, cell in enumerate(cells):
        if cell == "H":
            transition[state, :, state] = 1.0
        elif cell == "G":
            transition[state, :, sink] = 1.0
            reward[state, :] = 1.0 / gamma
        else:
            row, column = divmod(state, width)
            for action in range(4):
                directions = ((action - 1) % 4, action, (action + 1) % 4) if is_slippery else (action,)
                for direction in directions:
                    dr, dc = deltas[direction]
                    next_row = min(max(row + dr, 0), height - 1)
                    next_col = min(max(column + dc, 0), width - 1)
                    transition[state, action, next_row * width + next_col] += 1.0 / len(directions)
    transition[sink, :, sink] = 1.0

    model = TabularMDP(
        transition=transition,
        reward=reward,
        gamma=gamma,
        alpha=alpha,
        radius=radius,
        name=f"frozen-lake-{selected_map_name}-{'slippery' if is_slippery else 'deterministic'}",
        metadata={
            "family": "frozen_lake",
            "map_name": selected_map_name,
            "desc": list(rows),
            "grid_shape": [height, width],
            "n_grid_states": n_grid,
            "start_state": cells.index("S"),
            "goal_state": goal,
            "hole_states": holes,
            "sink_state": sink,
            "fixed_transition_states": sorted(holes + [goal, sink]),
            "action_names": ["left", "down", "right", "up"],
            "is_slippery": bool(is_slippery),
            "slip_outcome_probability": 1.0 / 3.0 if is_slippery else 1.0,
            "reward_convention": "goal pays 1/gamma, then transitions to zero-reward absorbing sink",
            "return_equivalence": "canonical discounted entry rewards for starts outside the goal",
            "time_limit": None,
            "reference": "https://gymnasium.farama.org/environments/toy_text/frozen_lake/",
        },
    )
    model.radius[holes + [goal, sink], :] = 0.0
    return model
