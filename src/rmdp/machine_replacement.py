"""The two-action machine-replacement benchmark, adapted to forward KL.

The nominal model follows Wiesemann, Kuhn and Rustem (2013), Section 6,
and the explicit diagrams in Grand-Clément and Kroer (2021), ICML
supplement Section G, Figures 6--7.  Their source URLs are recorded below.
The original nominal dynamics and raw negative-cost rewards are retained;
the ambiguity set and policy regularization use this project's conventions.
"""

from __future__ import annotations

import numpy as np

from .environments import TabularMDP, _positive_integer


WAIT = 0
REPAIR = 1

MACHINE_REPLACEMENT_SOURCES = (
    {
        "title": "Robust Markov Decision Processes (Wiesemann, Kuhn and Rustem)",
        "url": "https://optimization-online.org/wp-content/uploads/2010/05/2610.pdf",
        "location": "Section 6, Figure 7; ten states, two actions, discount 0.8",
    },
    {
        "title": "First-Order Methods for Wasserstein Distributionally Robust MDPs",
        "url": "https://proceedings.mlr.press/v139/clement21a/clement21a-supp.pdf",
        "location": "Supplement Section G, Figures 6 and 7 (PDF page 16)",
    },
)


def make_machine_replacement(
    n_states: int = 10,
    gamma: float = 0.8,
    alpha: float = 1.0,
    radius: float | np.ndarray = 0.05,
    reward_scale: float = 1.0,
    prior: np.ndarray | None = None,
) -> TabularMDP:
    """Build the standard two-action deterioration/repair model.

    Operative states are numbered ``0,...,n_states-3`` from healthy to worst.
    The final two states are normal repair ``R1`` and prolonged repair ``R2``.
    Action ``WAIT=0`` keeps an operative state with probability .2 and moves
    it one deterioration level with probability .8; the worst level remains
    fixed. Waiting at R1 leaves it fixed; waiting at R2 returns to healthy
    with probability .8 and otherwise remains at R2.

    Action ``REPAIR=1`` at any operative state moves to R1 with probability
    .1, to R2 with probability .6, and deteriorates one level (clamped at the
    worst level) with probability .3. At R1 it remains there with probability
    .4 and moves to R2 with probability .6. At R2 it remains there surely.

    The state costs are 0, except 20 at the worst operative state, 2 at R1,
    and 10 at R2; rewards are minus these costs, multiplied by the explicit
    ``reward_scale``. No constant shift or implicit normalization is applied.
    In particular, scaling rewards alone does not scale ``alpha``.

    Ambiguity is independent per state/action row, ``KL(p || p_nom) <= radius``;
    structural zeros remain impossible. This differs from the source papers'
    distributional/ellipsoidal uncertainty and adds policy KL regularization.
    More states extend the operative chain as described in the ICML supplement.
    """
    n_states = _positive_integer(n_states, "n_states")
    if n_states < 4:
        raise ValueError("n_states must be at least 4 (two operative and two repair states)")
    reward_scale = float(reward_scale)
    if not np.isfinite(reward_scale) or reward_scale <= 0.0:
        raise ValueError("reward_scale must be finite and strictly positive")

    n_operative = n_states - 2
    worst, r1, r2 = n_operative - 1, n_operative, n_operative + 1
    transition = np.zeros((n_states, 2, n_states), dtype=float)
    for state in range(n_operative):
        successor = min(state + 1, worst)
        # += merges the two wait outcomes at the worst operative state.
        transition[state, WAIT, state] += 0.2
        transition[state, WAIT, successor] += 0.8
        transition[state, REPAIR, successor] = 0.3
        transition[state, REPAIR, r1] = 0.1
        transition[state, REPAIR, r2] = 0.6
    transition[r1, WAIT, r1] = 1.0
    transition[r2, WAIT, 0] = 0.8
    transition[r2, WAIT, r2] = 0.2
    transition[r1, REPAIR, r1] = 0.4
    transition[r1, REPAIR, r2] = 0.6
    transition[r2, REPAIR, r2] = 1.0

    paper_cost = np.zeros(n_states)
    paper_cost[[worst, r1, r2]] = [20.0, 2.0, 10.0]
    reward = np.repeat((-reward_scale * paper_cost)[:, None], 2, axis=1)
    return TabularMDP(
        transition=transition,
        reward=reward,
        gamma=gamma,
        alpha=alpha,
        radius=radius,
        prior=prior,
        name=f"machine-replacement-S{n_states}",
        metadata={
            "family": "machine_replacement",
            "variant": "Wiesemann-Grand-Clement-Kroer two-action nominal model",
            "n_states": n_states,
            "n_actions": 2,
            "n_operative_states": n_operative,
            "state_labels": [str(i + 1) for i in range(n_operative)] + ["R1", "R2"],
            "action_labels": ["wait", "repair"],
            "healthy_state": 0,
            "worst_operative_state": worst,
            "normal_repair_state": r1,
            "prolonged_repair_state": r2,
            "initial_distribution": np.full(n_states, 1.0 / n_states).tolist(),
            "paper_state_costs": paper_cost.tolist(),
            "reward_scale": reward_scale,
            "reward_convention": "r(s,a) = -reward_scale * paper_state_cost(s)",
            "reward_timing": "current state, independent of chosen action",
            "nominal_model_is_fixed": True,
            "sources": [dict(source) for source in MACHINE_REPLACEMENT_SOURCES],
            "ambiguity": "independent (s,a)-rectangular KL(p || p_nom) <= radius(s,a)",
            "structural_zeros_preserved": True,
            "policy_regularization": "alpha * KL(policy(s) || prior(s))",
            "adaptation": "nominal model retained; source ambiguity replaced by rowwise forward KL and policy regularization added",
        },
    )
