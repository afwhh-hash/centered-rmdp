"""Theory-derived compact domains and the explicit seven-block MP/OE pilot."""
import time
import numpy as np
from scipy.special import logsumexp, xlogy
from rmdp.kl import solve_kl_rows
from policy_constraints.solver import Point, Oracle, recenter, divergence
from .problem import backup, residual_bound, row_brackets


def starting_center(mdp, policies):
    lower = (mdp.reward.min() - mdp.alpha * np.max(np.sum(
        xlogy(policies.bar, policies.bar / mdp.prior), 1))) / (1 - mdp.gamma)
    upper = mdp.reward.max() / (1 - mdp.gamma)
    # A nonconstant reward-based shape avoids the nonunique hard-KL row
    # minimizer at an exactly constant value vector. No Bellman solve is used.
    shape = mdp.reward.mean(1)
    return np.full(mdp.n_states, (lower + upper) / 2) + shape - shape.mean()


class CertifiedOracle(Oracle):
    def __init__(self, mdp, policies, center):
        # Objective scaling keeps typical flow multipliers near one as S grows.
        super().__init__(mdp, policies, center, c=np.full(mdp.n_states, 1 - mdp.gamma))
        self.cached_y = self.cached_inner = self.cached_m = None
        self.policy_newton_iterations = self.policy_fallbacks = 0
        self.minimum_positive_temperature = np.inf
        self.zero_temperature_rows = 0

    def envelope(self, y):
        self.envelope_calls += 1
        mdp = self.mdp
        v = self.center + mdp.alpha * np.log(y)
        inner = solve_kl_rows(mdp.transition.reshape(-1, mdp.n_states), v, mdp.radius.ravel())
        positive = inner.temperature[(inner.temperature > 0) & np.isfinite(inner.temperature)]
        if positive.size:
            self.minimum_positive_temperature = min(self.minimum_positive_temperature, float(positive.min()))
        self.zero_temperature_rows += int(np.count_nonzero(inner.temperature == 0))
        logm = (mdp.reward - self.center[:, None] + mdp.gamma * inner.value.reshape(mdp.reward.shape)) / mdp.alpha
        if np.max(np.abs(logm)) > 650:
            raise FloatingPointError('Envelope scale requires a better certified center')
        m = np.exp(logm)
        J = mdp.gamma * m.ravel()[:, None] * inner.probabilities / y[None, :]
        self.cached_y, self.cached_inner, self.cached_m = y.copy(), inner, m
        return m, J, inner.probabilities.reshape(mdp.transition.shape)

    def local(self, logq):
        self.auxiliary_solves += 1
        result = self.policies.solve(np.log(self.mdp.prior) + logq)
        self.policy_newton_iterations += result.iterations
        self.policy_fallbacks += result.fallbacks
        return result

    def log_bounds(self, y):
        if self.cached_y is None or not np.array_equal(y, self.cached_y):
            self.envelope(y)
        m = self.mdp
        v = self.center + m.alpha * np.log(y)
        lo, hi = row_brackets(m.transition.reshape(-1, m.n_states), v,
                              m.radius.ravel(), self.cached_inner)
        return ((m.reward - self.center[:, None] + m.gamma * lo.reshape(m.reward.shape)) / m.alpha,
                (m.reward - self.center[:, None] + m.gamma * hi.reshape(m.reward.shape)) / m.alpha)

    def counters(self):
        return {**super().counters(), 'policy_newton_iterations': self.policy_newton_iterations,
                'policy_fallbacks': self.policy_fallbacks,
                'minimum_positive_nature_temperature': float(self.minimum_positive_temperature),
                'zero_temperature_nature_rows': self.zero_temperature_rows}


class CertifiedDomain:
    def __init__(self, oracle, z, certificate, log_m_lo, log_m_hi, margin=.10):
        m, p = oracle.mdp, oracle.policies
        w = certificate / m.alpha
        ylo, yhi = np.exp(-w - margin), np.exp(w + margin)
        qlo, qhi = log_m_lo - m.gamma * w - margin, log_m_hi + m.gamma * w + margin
        D = np.sum(xlogy(p.bar, p.bar / m.prior), 1) + logsumexp(
            np.log(m.prior) + qhi, 1) - np.sum(p.bar * qlo, 1)
        logeps = np.log(p.bar) + (-D[:, None] + (1 - p.bar) * np.log1p(-p.bar)) / p.bar
        logxlo = np.log(.5 * ylo) + logeps
        if min(np.min(logxlo), np.min(qlo), np.log(ylo)) < -690 or max(np.max(qhi), np.log(yhi)) > 650:
            raise FloatingPointError('Certified domain exceeds float range; improve the center')
        self.lower = [np.full_like(z.y, ylo), np.exp(qlo), np.exp(logxlo)]
        self.upper = [np.full_like(z.y, yhi), np.exp(qhi), np.full_like(z.x, yhi)]
        # Widening to retain a transported iterate preserves the proven bounds.
        for i, a in enumerate(z.blocks()[:3]):
            self.lower[i] = np.minimum(self.lower[i], .9 * a)
            self.upper[i] = np.maximum(self.upper[i], 1.1 * a)
        W = oracle.c.sum() * yhi / (1 - m.gamma)
        T = W / ylo
        theory = [T * (1 + D * np.max(np.abs(p.b) / p.sigma, 1)),
                  W / np.exp(qlo), np.full_like(z.tau, T), T * D[:, None] / p.sigma]
        self.caps = [np.maximum(1.1 * a + .01, 1.1 * np.abs(current) + .01)
                     for a, current in zip(theory, z.blocks()[3:])]
        self.certificate, self.D = float(certificate), D
        self.primal_clips = self.dual_clips = 0

    def prox(self, z, f, eta, beta):
        blocks = []
        for i, (a, g) in enumerate(zip(z.blocks()[:3], f.blocks()[:3])):
            raw = np.log(a) - eta * g
            lo, hi = np.log(self.lower[i]), np.log(self.upper[i])
            self.primal_clips += int(np.count_nonzero((raw < lo) | (raw > hi)))
            blocks.append(np.exp(np.clip(raw, lo, hi)))
        for i, (a, g) in enumerate(zip(z.blocks()[3:], f.blocks()[3:])):
            raw = a - beta * g
            lo = -self.caps[i] if i == 0 else 0.
            self.dual_clips += int(np.count_nonzero((raw > self.caps[i]) | ((raw < lo) if i == 0 else False)))
            blocks.append(np.clip(raw, lo, self.caps[i]))
        return Point(*blocks)

    def contains(self, z, tolerance=1e-9):
        return (all(np.all(a >= lo - tolerance) and np.all(a <= hi + tolerance)
                    for a, lo, hi in zip(z.blocks()[:3], self.lower, self.upper))
                and all(np.all(np.abs(a) <= cap + tolerance) and (i == 0 or np.all(a >= -tolerance))
                        for i, (a, cap) in enumerate(zip(z.blocks()[3:], self.caps))))

    def as_dict(self):
        return {'lower': [a.tolist() for a in self.lower], 'upper': [a.tolist() for a in self.upper],
                'caps': [a.tolist() for a in self.caps], 'D': self.D.tolist(),
                'certificate': self.certificate, 'primal_clips': self.primal_clips,
                'dual_clips': self.dual_clips, 'construction': 'analytical optimal-saddle bounds with positive margins; no width truncation'}


def quality(oracle, z, tight=False):
    m, p = oracle.mdp, oracle.policies
    loglo, loghi = oracle.log_bounds(z.y)
    raw = z.x / z.x.sum(1, keepdims=True)
    if tight:
        local = oracle.local((loglo + loghi) / 2)
        pi, xi = local.policy, local.xi
    else:
        pi = p.repair(raw)
        xi = np.divide(z.eta, z.tau[:, None], out=np.zeros_like(z.eta), where=z.tau[:, None] > 1e-14)
    lo = np.sum(pi * loglo - xlogy(pi, pi / m.prior), 1)
    hi = logsumexp(np.log(m.prior) + loghi - np.einsum('ska,sk->sa', p.B, xi), 1) + np.sum(p.b * xi, 1)
    v_certificate = m.alpha * max(np.max(np.abs(lo - np.log(z.y))),
                                   np.max(np.abs(hi - np.log(z.y)))) / (1 - m.gamma)
    q_defect = m.alpha * max(np.max(np.abs(np.log(z.q) - loglo)), np.max(np.abs(np.log(z.q) - loghi)))
    norm = float(np.max(np.abs(z.x.sum(1) / z.y - 1)))
    entropy = np.sum(z.x * np.log(z.x / (m.prior * z.q)), 1) / z.y
    pol = np.einsum('ska,sa->sk', p.B, z.x) / z.y[:, None] - p.b
    ev, pv = max(0., float(entropy.max())), max(0., float(pol.max()))
    out = {'value_certificate': float(v_certificate), 'q_defect': float(q_defect),
           'q_error_upper_bound': float(q_defect + m.gamma * v_certificate),
           'normalization_relative_residual': norm, 'entropy_scaled_violation': ev,
           'policy_lift_scaled_violation': pv, 'raw_policy_violation': p.violation(raw),
           'certificate_policy_repair_change': float(np.max(np.abs(raw - pi))),
           'certificate_backup_interval_width': float(m.alpha * np.max(hi - lo)),
           'certificate_uses_local_optimizer': tight}
    out['selection_merit'] = out['q_error_upper_bound'] + m.alpha * (norm + ev + pv + out['raw_policy_violation'])
    return out


def initialize(mdp, policies):
    oracle = CertifiedOracle(mdp, policies, starting_center(mdp, policies))
    ones = np.ones(mdp.n_states)
    m, _, _ = oracle.envelope(ones)
    local = oracle.local(np.log(m))
    loglo, loghi = oracle.log_bounds(ones)
    lo = mdp.alpha * np.sum(local.policy * loglo - xlogy(local.policy, local.policy / mdp.prior), 1)
    hi = mdp.alpha * (logsumexp(np.log(mdp.prior) + loghi -
         np.einsum('ska,sk->sa', policies.B, local.xi), 1) + np.sum(policies.b * local.xi, 1))
    a, b = float(lo.min()), float(hi.max())
    oracle.center += (a + b) / (2 * (1 - mdp.gamma))
    E = (b - a) / (2 * (1 - mdp.gamma))
    m, _, P = oracle.envelope(ones)
    # Learn x from the deliberately suboptimal Slater policy. The local solve
    # supplies certificates/dual initialization and never replaces this block.
    z = Point(ones, m, policies.bar.copy(), np.zeros(mdp.n_states), np.zeros_like(m),
              np.zeros(mdp.n_states), np.zeros_like(policies.b))
    z = oracle.flow_reset(z, P)
    loglo, loghi = oracle.log_bounds(ones)
    domain = CertifiedDomain(oracle, z, E, loglo, loghi)
    return oracle, z, domain


def train(mdp, policies, method='mp', eta=.05, beta=.15, budget=6000,
          warm_budget=1200, log_every=500):
    if method not in ('mp', 'oe') or min(eta, beta) <= 0:
        raise ValueError('Unsupported update or step size')
    begin = time.perf_counter()
    oracle, z, domain = initialize(mdp, policies)
    initial_certificate = domain.certificate
    history, events = [], []
    average, weight = z.copy(), 0.
    cache, scale, iterations, rejects = None, 1., 0, 0
    frozen = warm_budget <= 0
    next_log, next_check = log_every, 100
    clips_before = [0, 0]

    def record(kind, point):
        metrics = quality(oracle, point)
        history.append({'kind': kind, 'calls': oracle.envelope_calls, 'iteration': iterations,
                        'seconds': time.perf_counter() - begin, 'center': oracle.center.tolist(),
                        'point': point.as_dict(), 'frozen': frozen, **metrics})
        return metrics

    record('initial', z)
    failure = None
    try:
        while oracle.envelope_calls < budget - 8:
            if oracle.envelope_calls >= next_check and not frozen:
                metrics = quality(oracle, z)
                last_warm = oracle.envelope_calls >= warm_budget
                if metrics['value_certificate'] < .7 * domain.certificate:
                    old_y = z.y.copy()
                    loglo, loghi = oracle.log_bounds(z.y)
                    oracle.center, z = recenter(oracle.center, z, mdp.alpha)
                    E = metrics['value_certificate']
                    # Same represented V: both envelope bounds scale by 1/y_old.
                    loglo -= np.log(old_y)[:, None]
                    loghi -= np.log(old_y)[:, None]
                    _, _, P = oracle.envelope(z.y)
                    z = oracle.flow_reset(z, P)
                    clips_before[0] += domain.primal_clips
                    clips_before[1] += domain.dual_clips
                    domain = CertifiedDomain(oracle, z, E, loglo, loghi)
                    events.append({'calls': oracle.envelope_calls, 'certificate': E})
                    cache = None
                if last_warm:
                    frozen = True
                    average, weight = z.copy(), 0.
                    record('freeze', z)
                next_check = oracle.envelope_calls + 100
            f, _, _ = oracle.operator(z)
            if method == 'oe':
                direction = f if cache is None else f.extrapolate(cache)
                nxt = domain.prox(z, direction, eta, beta)
                predictor, step_weight, cache = nxt, 1., f
            else:
                accepted = False
                while oracle.envelope_calls < budget - 7:
                    pp = domain.prox(z, f, eta * scale, beta * scale)
                    fp, _, _ = oracle.operator(pp)
                    nxt = domain.prox(z, fp, eta * scale, beta * scale)
                    lhs = sum(float(np.sum((a - b) * (p - n))) for a, b, p, n in
                              zip(fp.blocks(), f.blocks(), pp.blocks(), nxt.blocks()))
                    rhs = .9 * (divergence(pp, z, eta * scale, beta * scale) +
                                divergence(nxt, pp, eta * scale, beta * scale))
                    if lhs <= rhs + 1e-18:
                        accepted = True
                        break
                    scale *= .5
                    rejects += 1
                    if scale < 1e-12:
                        raise FloatingPointError('MP backtracking scale exhausted')
                if not accepted:
                    break
                predictor, step_weight = pp, scale
                scale = min(10., scale * 1.03)
            if frozen:
                weight += step_weight
                average = average.mixed(predictor, step_weight / weight)
            z = nxt
            iterations += 1
            if oracle.envelope_calls >= next_log and oracle.envelope_calls < budget - 9:
                record('last', z)
                if frozen and weight:
                    record('average', average)
                next_log = oracle.envelope_calls + log_every
    except (FloatingPointError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        failure = str(exc)
    if not frozen or not weight:
        average = z.copy()
    last_quality = record('last', z)
    average_quality = record('average', average)
    return {'method': method, 'eta': eta, 'beta': beta, 'budget': budget, 'warm_budget': warm_budget,
            'center': oracle.center.tolist(), 'last': z.as_dict(), 'average': average.as_dict(),
            'last_quality': last_quality, 'average_quality': average_quality,
            'initial_certificate': initial_certificate, 'events': events, 'history': history,
            'iterations': iterations, 'backtracks': rejects, 'frozen_average_weight': weight,
            'failure': failure, 'counters': oracle.counters(), 'domain': domain.as_dict(),
            'all_epoch_primal_clips': clips_before[0] + domain.primal_clips,
            'all_epoch_dual_clips': clips_before[1] + domain.dual_clips,
            'elapsed_seconds': time.perf_counter() - begin}


def solve_rvi(mdp, policies, method='plain', tolerance=1e-5, max_calls=1000):
    if method not in ('plain', 'warm', 'newton'):
        raise ValueError('Unsupported baseline')
    begin = time.perf_counter()
    values = starting_center(mdp, policies)
    xi, calls, local_iterations, fallbacks, linear_solves = None, 0, 0, 0, 0
    history = []

    def call(v):
        nonlocal calls, xi, local_iterations, fallbacks
        result = backup(mdp, policies, v, None if method == 'plain' else xi)
        calls += 1
        xi = result['xi']
        local_iterations += result['policy_iterations']
        fallbacks += result['policy_fallbacks']
        return result

    current = call(values)
    while calls < max_calls:
        bound = residual_bound(current, values, mdp.gamma)
        history.append({'calls': calls, 'seconds': time.perf_counter() - begin,
                        'value_certificate': bound, 'value': values.tolist()})
        if bound <= tolerance:
            break
        if method == 'newton':
            P = np.einsum('sa,saj->sj', current['policy'], current['transitions'])
            d = np.linalg.solve(np.eye(mdp.n_states) - mdp.gamma * P, current['value'] - values)
            linear_solves += 1
            candidate = values + d
            trial = call(candidate)
            if residual_bound(trial, candidate, mdp.gamma) < .9 * bound:
                values, current = candidate, trial
                continue
            if calls >= max_calls:
                break
        candidate = current['value']
        if method != 'plain':
            rlo, rhi = current['lower'] - values, current['upper'] - values
            # Common-level correction of the current center, followed by T.
            shift = (rlo.min() + rhi.max()) / (2 * (1 - mdp.gamma))
            candidate = candidate + mdp.gamma * shift
        values = candidate
        current = call(values)
    bound = residual_bound(current, values, mdp.gamma)
    return {'method': method, 'value': values, 'q': current['q'], 'policy': current['policy'],
            'xi': current['xi'], 'value_certificate': bound, 'target_reached': bound <= tolerance,
            'envelope_calls': calls, 'policy_newton_iterations': local_iterations,
            'policy_fallbacks': fallbacks, 'linear_solves': linear_solves,
            'history': history, 'elapsed_seconds': time.perf_counter() - begin}
