"""Synthetic robust rebalanced-portfolio problems for the tabular solvers.

The economic payoff follows the next-return gain minus quadratic risk penalty
in Neufeld, Sester and Šikić (2023), Section 4, Eq. (4.2). Their model has a
continuous return-history state, bounded monetary positions and Wasserstein or
normal-parameter ambiguity. This module instead provides an explicitly
synthetic finite scenario model with cash, long-only allocation choices and
rectangular forward-KL ambiguity. It is not a reproduction of their experiment.

Remembering the previous allocation in the state lets realized returns remain
inside nature's optimization while using the existing fixed ``r[s,a]`` API.
No nominal expected-return reward is substituted for an uncertain return.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .environments import TabularMDP, _positive_integer


PORTFOLIO_SOURCES = (
    "https://arxiv.org/html/2206.06109v2#S4",
    "https://github.com/juliansester/Robust-Portfolio-Optimization",
)

DEFAULT_RISKY_RETURNS = np.array([[-0.12], [0.02], [0.12]])
DEFAULT_MARKET_TRANSITION = np.array(
    [[0.65, 0.30, 0.05], [0.15, 0.70, 0.15], [0.05, 0.25, 0.70]]
)


def _nonnegative_scalar(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def make_robust_portfolio(
    n_allocations: int = 5,
    gamma: float = 0.8,
    alpha: float = 0.02,
    radius: float | np.ndarray = 0.05,
    prior: np.ndarray | None = None,
    risky_returns: Sequence[Sequence[float]] | np.ndarray | None = None,
    market_transition: np.ndarray | None = None,
    weights: Sequence[Sequence[float]] | np.ndarray | None = None,
    cash_return: float = 0.005,
    risk_aversion: float = 1.0,
    risk_matrix: np.ndarray | None = None,
    turnover_cost: float = 0.002,
    utility: str = "arithmetic",
    reward_scale: float = 1.0,
) -> TabularMDP:
    """Construct a finite, fully observed robust portfolio allocation model.

    State ``(j,b)`` records the observed market return scenario ``j`` and the
    allocation ``b`` held during that return. Its index is ``j*A+b``. Action
    ``a`` selects the allocation for the next period. The nominal next state
    is ``(k,a)`` with probability ``market_transition[j,k]``; all other holding
    transitions are structurally impossible. Nature may distort that market
    row within ``KL(p || p_nominal) <= radius[j*A+b,a]``. The uncertainty is
    rectangular, so nature can condition on the current holdings and action.

    ``risky_returns`` has shape ``(R,D)`` and contains simple returns on D risky
    assets in R market scenarios. ``weights`` has shape ``(A,D+1)``, with cash
    first, and every row lies in the long-only unit simplex. With one risky
    asset, omitting ``weights`` gives ``n_allocations`` evenly spaced cash/risky
    mixtures. Multiple risky assets require explicit allocation choices.
    The default R=3 transition matrix and returns are synthetic, not fitted
    to financial data. Other scenario counts require a supplied market matrix.

    Let ``u(j,b)`` be the realized portfolio return (or optional log gross
    return) minus ``risk_aversion * w_risky.T @ risk_matrix @ w_risky``. The
    fixed reward is ``reward_scale * (u(j,b)/gamma - turnover(b,a))``, where
    turnover is ``turnover_cost * 0.5 * ||weights[a]-weights[b]||_1``.
    The 1/gamma payout correction makes the discounted future realized gains
    equal the decision-time objective: for a trajectory, the reward sum is
    the fixed initial ``reward_scale*u(j0,b0)/gamma`` plus
    ``reward_scale * sum_t gamma**t [u(j[t+1],a[t])-turnover(b[t],a[t])]``.
    Policy KL regularization is charged at the original decision times.
    In particular, nature changes the payoff of the chosen future allocation.

    If no risk matrix is supplied, use the population covariance of the finite
    risky-return scenarios under equal scenario weights. This fixed quadratic
    penalty is not an adversarial variance estimate. Returns are utilities of
    a unit rebalanced portfolio; wealth is not a state and does not compound.
    ``alpha`` is in scaled reward units and is never rescaled automatically.
    The result works with exact and generative stochastic saddle oracles.
    """
    gamma = float(gamma)
    if not np.isfinite(gamma) or not 0 < gamma < 1:
        raise ValueError("gamma must satisfy 0 < gamma < 1")
    cash_return = float(cash_return)
    if not np.isfinite(cash_return) or cash_return <= -1:
        raise ValueError("cash_return must be finite and greater than -1")
    risk_aversion = _nonnegative_scalar(risk_aversion, "risk_aversion")
    turnover_cost = _nonnegative_scalar(turnover_cost, "turnover_cost")
    reward_scale = float(reward_scale)
    if not np.isfinite(reward_scale) or reward_scale <= 0:
        raise ValueError("reward_scale must be finite and strictly positive")
    if utility not in ("arithmetic", "log"):
        raise ValueError("utility must be 'arithmetic' or 'log'")

    returns = np.array(
        DEFAULT_RISKY_RETURNS if risky_returns is None else risky_returns,
        dtype=np.float64, copy=True,
    )
    if returns.ndim != 2 or min(returns.shape) < 1:
        raise ValueError("risky_returns must have shape (n_regimes, n_risky_assets)")
    if not np.all(np.isfinite(returns)) or np.any(returns <= -1):
        raise ValueError("risky_returns must contain finite simple returns greater than -1")
    n_regimes, n_risky = returns.shape

    if market_transition is None:
        if n_regimes != 3:
            raise ValueError("market_transition is required for a scenario count other than 3")
        market = DEFAULT_MARKET_TRANSITION.copy()
    else:
        market = np.array(market_transition, dtype=np.float64, copy=True)
    if market.shape != (n_regimes, n_regimes):
        raise ValueError("market_transition must have shape (n_regimes, n_regimes)")
    if not np.all(np.isfinite(market)) or np.any(market < 0):
        raise ValueError("market_transition must contain finite, nonnegative probabilities")
    if not np.allclose(market.sum(axis=1), 1, atol=1e-12, rtol=1e-12):
        raise ValueError("each market_transition row must sum to one")

    if weights is None:
        n_allocations = _positive_integer(n_allocations, "n_allocations")
        if n_risky != 1:
            raise ValueError("explicit weights are required for multiple risky assets")
        risky_weights = np.linspace(0, 1, n_allocations)
        allocations = np.column_stack((1 - risky_weights, risky_weights))
    else:
        allocations = np.array(weights, dtype=np.float64, copy=True)
    if allocations.ndim != 2 or allocations.shape[0] < 1 or allocations.shape[1] != n_risky + 1:
        raise ValueError("weights must have shape (n_actions, n_risky_assets + 1), cash first")
    if not np.all(np.isfinite(allocations)) or np.any(allocations < 0):
        raise ValueError("weights must contain finite, nonnegative values")
    if not np.allclose(allocations.sum(axis=1), 1, atol=1e-12, rtol=1e-12):
        raise ValueError("every allocation must sum to one")
    if np.unique(allocations, axis=0).shape[0] != allocations.shape[0]:
        raise ValueError("allocation choices must be distinct")
    n_actions = allocations.shape[0]

    if risk_matrix is None:
        centered = returns - returns.mean(axis=0)
        covariance = centered.T @ centered / n_regimes
        risk_matrix_origin = "population covariance of equally weighted synthetic scenarios"
    else:
        covariance = np.array(risk_matrix, dtype=np.float64, copy=True)
        risk_matrix_origin = "user supplied fixed positive semidefinite risk matrix"
    if covariance.shape != (n_risky, n_risky) or not np.all(np.isfinite(covariance)):
        raise ValueError("risk_matrix must be finite with shape (n_risky_assets, n_risky_assets)")
    if not np.allclose(covariance, covariance.T, atol=1e-12, rtol=1e-12):
        raise ValueError("risk_matrix must be symmetric")
    if np.min(np.linalg.eigvalsh(covariance)) < -1e-12:
        raise ValueError("risk_matrix must be positive semidefinite")

    simple_gain = (
        cash_return * allocations[:, 0][None, :]
        + returns @ allocations[:, 1:].T
    )
    portfolio_gain = simple_gain if utility == "arithmetic" else np.log1p(simple_gain)
    risk_cost = risk_aversion * np.einsum(
        "ad,de,ae->a", allocations[:, 1:], covariance, allocations[:, 1:]
    )
    realized_utility = portfolio_gain - risk_cost[None, :]
    switching = turnover_cost * 0.5 * np.abs(
        allocations[:, None, :] - allocations[None, :, :]
    ).sum(axis=-1)

    n_states = n_regimes * n_actions
    transition = np.zeros((n_states, n_actions, n_states))
    for regime in range(n_regimes):
        for held in range(n_actions):
            state = regime * n_actions + held
            for action in range(n_actions):
                transition[state, action, np.arange(n_regimes) * n_actions + action] = market[regime]
    reward = reward_scale * (
        realized_utility.reshape(-1, 1) / gamma
        - np.tile(switching, (n_regimes, 1))
    )
    if not np.all(np.isfinite(reward)):
        raise ValueError("portfolio reward exceeds finite numerical range")

    return TabularMDP(
        transition, reward, gamma=gamma, alpha=alpha, radius=radius, prior=prior,
        name=f"portfolio-R{n_regimes}-A{n_actions}-D{n_risky}-{utility}",
        metadata={
            "family": "robust_portfolio",
            "model_origin": "source-inspired synthetic finite-tabular adaptation; not a paper reproduction",
            "sources": list(PORTFOLIO_SOURCES),
            "n_regimes": n_regimes,
            "n_risky_assets": n_risky,
            "n_states": n_states,
            "n_actions": n_actions,
            "state_index": "regime * n_actions + previous_allocation_index",
            "state_coordinates": [[j, b] for j in range(n_regimes) for b in range(n_actions)],
            "action_weights": allocations.tolist(),
            "weight_order": ["cash"] + [f"risky_asset_{i + 1}" for i in range(n_risky)],
            "risky_returns": returns.tolist(),
            "cash_return": cash_return,
            "market_transition": market.tolist(),
            "risk_matrix": covariance.tolist(),
            "risk_matrix_origin": risk_matrix_origin,
            "risk_aversion": risk_aversion,
            "turnover_cost": turnover_cost,
            "turnover_definition": "0.5 times L1 distance between previous and next allocations",
            "utility": utility,
            "realized_utility": realized_utility.tolist(),
            "reward_scale": reward_scale,
            "reward_timing": "scaled realized previous-holding utility / gamma minus current turnover cost",
            "initial_payoff_constant": "reward_scale * realized_utility[initial_regime, initial_holding] / gamma",
            "market_uncertainty": "(s,a)-rectangular forward KL(p || nominal); structural support preserved",
            "uncertainty_scope": "next market scenario only; chosen next allocation is deterministic",
            "wealth_compounds": False,
            "data_calibration": "none; finite synthetic market scenarios and transition probabilities",
        },
    )
