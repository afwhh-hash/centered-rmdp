"""Maintenance model, batched policy oracle, and numerical witness bounds.

Certificate formulas are valid in exact arithmetic. Floating-point witnesses
are checked with explicit numerical margins, not directed-rounding arithmetic.
No inverse construction of the optimal value or policy is used in this model.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp, xlogy
from rmdp.environments import TabularMDP
from rmdp.kl import solve_kl_rows


@dataclass
class PolicyResult:
    policy: np.ndarray
    xi: np.ndarray
    log_g: np.ndarray
    upper: np.ndarray
    iterations: int
    fallbacks: int


class Policies:
    def __init__(self, B, b, bar):
        self.B, self.b, self.bar = map(lambda a: np.asarray(a, float).copy(), (B, b, bar))
        self.S, self.K, self.A = self.B.shape
        if self.K not in (1, 2) or self.b.shape != (self.S, self.K):
            raise ValueError('This batched pilot supports one or two restrictions')
        self.sigma = self.b - np.einsum('ska,sa->sk', self.B, self.bar)
        if np.any(self.bar <= 0) or not np.allclose(self.bar.sum(1), 1):
            raise ValueError('A positive probability Slater witness is required')
        if np.any(self.sigma <= 0):
            raise ValueError('Policy Slater slacks must be strictly positive')

    def violation(self, pi):
        return float(max(0., np.max(np.einsum('ska,sa->sk', self.B, pi) - self.b)))

    def repair(self, pi):
        pi = np.maximum(pi, 0.)
        pi = pi / pi.sum(1, keepdims=True)
        v = np.maximum(np.einsum('ska,sa->sk', self.B, pi) - self.b, 0.)
        theta = np.max(v / (self.sigma + v), axis=1)
        theta = np.minimum(1., theta + 2e-12)
        out = (1 - theta[:, None]) * pi + theta[:, None] * self.bar
        if self.violation(out) > 2e-13:
            raise FloatingPointError('Certificate witness repair failed')
        return out

    feasible_readout = repair

    def solve(self, log_weights, start=None, tolerance=2e-11):
        """Batched projected Newton on the convex one/two-variable dual.

        Warm starts are optional. Failed KKT checks use an independently
        implemented bounded scalar/vector optimizer, never a success flag alone.
        """
        lw = np.asarray(log_weights, float)
        if lw.shape != (self.S, self.A) or not np.all(np.isfinite(lw)):
            raise ValueError('Invalid policy scores')
        xi = np.zeros_like(self.b) if start is None else np.maximum(start, 0.).copy()

        def evaluate(xx):
            logits = lw - np.einsum('ska,sk->sa', self.B, xx)
            logz = logsumexp(logits, axis=1)
            pi = np.exp(logits - logz[:, None])
            mean = np.einsum('ska,sa->sk', self.B, pi)
            return logz + np.sum(self.b * xx, 1), self.b - mean, pi, mean

        iterations = 0
        for iterations in range(1, 61):
            value, g, pi, mean = evaluate(xi)
            kkt = np.where(xi > 1e-10, np.abs(g), np.maximum(-g, 0.))
            live = np.max(kkt, 1) > tolerance
            if not np.any(live):
                break
            centered = self.B - mean[:, :, None]
            H = np.einsum('ska,sla,sa->skl', centered, centered, pi)
            free = ((xi > 1e-12) | (g < 0.)) & live[:, None]
            H *= free[:, :, None] * free[:, None, :]
            H += np.eye(self.K)[None] * np.where(free, 1e-12, 1.)[:, :, None]
            d = np.linalg.solve(H, (-g * free)[:, :, None])[:, :, 0]
            # Projection can remove a Newton component; ensure descent.
            trial_d = np.maximum(xi + d, 0.) - xi
            bad = np.sum(g * trial_d, 1) >= 0
            d[bad] = -g[bad] * free[bad]
            step = np.ones(self.S)
            pending = live.copy()
            accepted = xi.copy()
            for _ in range(35):
                candidate = np.maximum(xi + step[:, None] * d, 0.)
                new_value, _, _, _ = evaluate(candidate)
                slope = np.sum(g * (candidate - xi), 1)
                ok = pending & (new_value <= value + 1e-4 * slope + 2e-15)
                accepted[ok] = candidate[ok]
                pending &= ~ok
                if not np.any(pending):
                    break
                step[pending] *= .5
            xi[live] = accepted[live]
        _, g, pi, _ = evaluate(xi)
        kkt = np.max(np.where(xi > 1e-9, np.abs(g), np.maximum(-g, 0.)), 1)
        failed = np.flatnonzero(kkt > 5e-9)
        for s in failed:
            def objective(xx):
                logits = lw[s] - self.B[s].T @ xx
                lz = logsumexp(logits)
                pp = np.exp(logits - lz)
                return lz + self.b[s] @ xx, self.b[s] - self.B[s] @ pp
            fit = minimize(objective, xi[s], jac=True, method='L-BFGS-B',
                           bounds=[(0, None)] * self.K,
                           options={'ftol': 2e-15, 'gtol': 1e-12, 'maxiter': 1000, 'maxls': 50})
            xi[s] = np.maximum(fit.x, 0.)
        value, g, raw, _ = evaluate(xi)
        pi = self.repair(raw)
        lower = np.sum(pi * lw - xlogy(pi, pi), 1)
        gap = value - lower
        if np.max(gap) > 2e-8 or np.min(gap) < -2e-12:
            raise RuntimeError(f'Local primal/dual gap failed: {gap.min()}, {gap.max()}')
        return PolicyResult(pi, xi, lower, value, iterations, len(failed))


def _nominal_bad_mass(worst_probability, radius):
    if radius == 0:
        return worst_probability
    w = worst_probability
    def equation(logit):
        p = 1 / (1 + np.exp(-logit))
        return w * np.log(w / p) + (1 - w) * np.log((1 - w) / (1 - p)) - radius
    return 1 / (1 + np.exp(-brentq(equation, -60., np.log(w / (1 - w)))))


def make_model(states=8, gamma=.7, alpha=.5, radius=.02, restrictions='both', row_centered=False):
    if states < 6 or restrictions not in ('both', 'risk', 'budget'):
        raise ValueError('Need at least six states and a supported restriction set')
    grid = np.linspace(0., 1., states)
    bad = grid >= .88
    good_grid = grid[~bad]
    action_cost = np.array([0., 1., 3., 8.])
    base_risk = np.array([.20, .12, .05, .01])
    severity = .65 + .7 * grid
    risk = severity[:, None] * base_risk
    nominal_bad = np.array([_nominal_bad_mass(x, radius) for x in risk.ravel()]).reshape(states, 4)
    transition = np.empty((states, 4, states))
    improvement = np.array([-.08, .08, .30, .85])
    for s in range(states):
        for a in range(4):
            target = np.clip(grid[s] - improvement[a], 0., good_grid[-1])
            weights = np.exp(-.5 * ((good_grid - target) / .16) ** 2) + 1e-8
            transition[s, a, ~bad] = (1 - nominal_bad[s, a]) * weights / weights.sum()
            transition[s, a, bad] = nominal_bad[s, a] / bad.sum()
    reward = -.20 * grid[:, None] - .005 * action_cost[None, :]
    mdp = TabularMDP(transition, reward, gamma=gamma, alpha=alpha, radius=radius,
                    name=f'four-action-maintenance-S{states}-g{gamma}-{restrictions}')
    # Normalize each physical cap to one. Both rows then have stable units.
    physical_B = np.stack([np.broadcast_to(action_cost, (states, 4)), risk], axis=1)
    physical_b = np.column_stack([np.full(states, 4.), .06 * severity])
    rows = [0, 1] if restrictions == 'both' else [1] if restrictions == 'risk' else [0]
    B = physical_B[:, rows] / physical_b[:, rows, None]
    b = np.ones((states, len(rows)))
    if row_centered:
        B = B - b[:, :, None]
        b = np.zeros_like(b)
    bar = np.tile([.05, .10, .65, .20], (states, 1))
    policies = Policies(B, b, bar)
    return mdp, policies, {
        'action_names': ['operate', 'light maintenance', 'major maintenance', 'replace'],
        'action_cost': action_cost, 'worst_case_risk': risk, 'risk_cap': physical_b[:, 1],
        'budget_cap': 4., 'bad_states': np.flatnonzero(bad), 'restrictions': restrictions,
        'row_centered': row_centered,
        'physical_B': physical_B, 'physical_b': physical_b,
        'construction': 'Gaussian good-state deterioration/repair with Bernoulli-KL-calibrated bad-state mass; fixed rewards, no optimal-policy inverse construction',
    }


def row_brackets(nominal, values, radii, inner):
    """Hard-KL scalar witnesses; finite checks with a numerical guard."""
    n = len(nominal)
    v = np.broadcast_to(values, nominal.shape)
    p = (1 - 1e-10) * inner.probabilities + 1e-10 * nominal
    kl = np.sum(xlogy(p, np.divide(p, nominal, out=np.ones_like(p), where=nominal > 0)), 1)
    if np.max(kl - radii) > 2e-12:
        raise FloatingPointError('Nature witness violates its KL ball')
    upper = np.sum(p * v, 1)
    lower = np.min(np.where(nominal > 0, v, np.inf), 1)
    zero = radii == 0
    lower[zero] = upper[zero] = np.sum(nominal[zero] * v[zero], 1)
    active = np.isfinite(inner.temperature) & (inner.temperature > 0) & ~zero
    t = inner.temperature[active]
    with np.errstate(divide='ignore'):
        lp = np.log(nominal[active])
    v0 = lower[active].copy()
    lower[active] = v0 - t * (logsumexp(lp - (v[active] - v0[:, None]) / t[:, None], 1) + radii[active])
    guard = 2e-12 * (1 + np.max(np.abs(v), 1))
    if np.any(lower > upper + guard):
        raise FloatingPointError('Nature primal/dual bounds crossed')
    return lower - guard, upper + guard


def backup(mdp, policies, values, dual_start=None):
    S = mdp.n_states
    rows = mdp.transition.reshape(-1, S)
    inner = solve_kl_rows(rows, values, mdp.radius.ravel())
    phi_lo, phi_hi = row_brackets(rows, values, mdp.radius.ravel(), inner)
    q = mdp.reward + mdp.gamma * inner.value.reshape(mdp.reward.shape)
    local = policies.solve(np.log(mdp.prior) + q / mdp.alpha, start=dual_start)
    q_lo = mdp.reward + mdp.gamma * phi_lo.reshape(q.shape)
    q_hi = mdp.reward + mdp.gamma * phi_hi.reshape(q.shape)
    lower = np.sum(local.policy * q_lo, 1) - mdp.alpha * np.sum(xlogy(local.policy, local.policy / mdp.prior), 1)
    upper = mdp.alpha * (logsumexp(np.log(mdp.prior) + q_hi / mdp.alpha -
        np.einsum('ska,sk->sa', policies.B, local.xi), 1) + np.sum(policies.b * local.xi, 1))
    return {'value': mdp.alpha * local.log_g, 'lower': lower, 'upper': upper,
            'q': q, 'policy': local.policy, 'xi': local.xi,
            'transitions': inner.probabilities.reshape(mdp.transition.shape),
            'policy_iterations': local.iterations, 'policy_fallbacks': local.fallbacks}


def residual_bound(result, values, gamma):
    return float(max(np.max(np.abs(result['lower'] - values)),
                     np.max(np.abs(result['upper'] - values))) / (1 - gamma))
