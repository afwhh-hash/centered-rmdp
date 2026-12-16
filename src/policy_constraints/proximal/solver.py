"""Four-block (x,q,lambda,tau) Mirror-Prox with policy-feasible iterates."""
from dataclasses import dataclass
import time
import numpy as np
from scipy.special import logsumexp, xlogy
from rmdp.followup_refinement import _entropy_logs
from policy_constraints.four_action.solver import CertifiedOracle, starting_center
from .projection import Projector


@dataclass
class Point:
    x: np.ndarray
    q: np.ndarray
    lam: np.ndarray
    tau: np.ndarray

    @property
    def y(self):
        return self.x.sum(axis=1)

    def blocks(self):
        return self.x, self.q, self.lam, self.tau

    def copy(self):
        return Point(*(a.copy() for a in self.blocks()))

    def mixed(self, other, fraction):
        return Point(*(a * (1 - fraction) + b * fraction for a, b in zip(self.blocks(), other.blocks())))

    def as_dict(self):
        return {key: a.tolist() for key, a in zip(('x', 'q', 'lam', 'tau'), self.blocks())}

    @classmethod
    def from_dict(cls, value):
        return cls(*(np.asarray(value[key], float) for key in ('x', 'q', 'lam', 'tau')))


class Oracle(CertifiedOracle):
    def operator(self, z):
        self.operator_calls += 1
        m, J, P = self.envelope(z.y)
        log_ratio = np.log(z.x) - np.log(self.mdp.prior) - np.log(z.q)
        f = Point((-self.c - J.T @ z.lam.ravel())[:, None] +
                  z.tau[:, None] * (log_ratio + 1),
                  z.lam - z.tau[:, None] * z.x / z.q,
                  m - z.q, -np.sum(z.x * log_ratio, 1))
        if not all(np.all(np.isfinite(a)) for a in f.blocks()):
            raise FloatingPointError('Nonfinite four-block operator')
        return f, m, P

    def flow_reset(self, z, P=None):
        if P is None:
            _, _, P = self.envelope(z.y)
        pi = z.x / z.y[:, None]
        transition = np.einsum('sa,saj->sj', pi, P)
        self.linear_solves += 1
        omega = np.linalg.solve(np.eye(self.mdp.n_states) - self.mdp.gamma * transition.T, self.c * z.y)
        return Point(z.x.copy(), z.q.copy(), omega[:, None] * pi / z.q, omega / z.y)


class Domain:
    def __init__(self, oracle, z, certificate, log_m_lo, log_m_hi, geometry=None, margin=.1):
        m, p = oracle.mdp, oracle.policies
        S, A = z.x.shape
        w = certificate / m.alpha
        self.mass_lo = np.minimum(np.full(S, np.exp(-w - margin)), .9 * z.y)
        self.mass_hi = np.maximum(np.full(S, np.exp(w + margin)), 1.1 * z.y)
        qlo = np.minimum(log_m_lo - m.gamma * w - margin, np.log(.9 * z.q))
        qhi = np.maximum(log_m_hi + m.gamma * w + margin, np.log(1.1 * z.q))
        D = np.sum(xlogy(p.bar, p.bar / m.prior), 1) + logsumexp(
            np.log(m.prior) + qhi, 1) - np.sum(p.bar * qlo, 1)
        log_epsilon = np.log(p.bar) + (-D[:, None] + (1 - p.bar) * np.log1p(-p.bar)) / p.bar
        log_xlo = np.minimum(np.log(.5 * self.mass_lo[:, None]) + log_epsilon, np.log(.9 * z.x))
        if min(log_xlo.min(), qlo.min(), np.log(self.mass_lo).min()) < -690 or max(qhi.max(), np.log(self.mass_hi).max()) > 650:
            raise FloatingPointError('Certified prox domain exceeds floating-point range')
        self.xlo, self.qlo, self.qhi = np.exp(log_xlo), np.exp(qlo), np.exp(qhi)
        self.H = p.B - p.b[:, :, None]
        normals = np.concatenate([-np.broadcast_to(np.eye(A), (S, A, A)),
            np.ones((S, 1, A)), -np.ones((S, 1, A)), self.H], axis=1)
        rhs = np.concatenate([-self.xlo, self.mass_hi[:, None], -self.mass_lo[:, None],
                              np.zeros_like(p.b)], axis=1)
        interior = ((self.mass_lo + self.mass_hi) / 2)[:, None] * p.bar
        self.projector = Projector(normals, rhs, interior, np.arange(A + 2, A + 2 + p.K), geometry)
        W = oracle.c.sum() * self.mass_hi.max() / (1 - m.gamma)
        T = W / self.mass_lo.min()
        self.lambda_cap = np.maximum(1.1 * W / self.qlo + .01, 1.1 * np.abs(z.lam) + .01)
        self.tau_cap = np.maximum(np.full_like(z.tau, 1.1 * T + .01), 1.1 * np.abs(z.tau) + .01)
        self.certificate, self.D = float(certificate), D
        self.q_clips = self.dual_clips = 0

    def prox(self, z, f, eta_x, eta_q, beta):
        x, projection_dual = self.projector.project(z.x - eta_x * f.x)
        raw_q = np.log(z.q) - eta_q * f.q
        self.q_clips += int(np.count_nonzero((raw_q < np.log(self.qlo)) | (raw_q > np.log(self.qhi))))
        q = np.exp(np.clip(raw_q, np.log(self.qlo), np.log(self.qhi)))
        lam, tau = z.lam - beta * f.lam, z.tau - beta * f.tau
        self.dual_clips += int(np.count_nonzero(lam > self.lambda_cap) + np.count_nonzero(tau > self.tau_cap))
        return (Point(x, q, np.clip(lam, 0., self.lambda_cap), np.clip(tau, 0., self.tau_cap)),
                projection_dual / eta_x)

    def contains(self, z, tolerance=1e-9):
        return (np.all(z.x >= self.xlo - tolerance) and np.all(z.y >= self.mass_lo - tolerance)
                and np.all(z.y <= self.mass_hi + tolerance)
                and np.max(np.einsum('ska,sa->sk', self.H, z.x)) <= tolerance
                and np.all(z.q >= self.qlo - tolerance) and np.all(z.q <= self.qhi + tolerance)
                and np.all(z.lam >= -tolerance) and np.all(z.lam <= self.lambda_cap + tolerance)
                and np.all(z.tau >= -tolerance) and np.all(z.tau <= self.tau_cap + tolerance))

    def as_dict(self):
        return {key: getattr(self, key).tolist() for key in
                ('mass_lo', 'mass_hi', 'xlo', 'qlo', 'qhi', 'H', 'lambda_cap', 'tau_cap', 'D')} | {
                    'certificate': self.certificate, 'q_box_contacts': self.q_clips,
                    'dual_cap_contacts': self.dual_clips}


def quality(oracle, z, normal_policy, tight=False):
    m, p = oracle.mdp, oracle.policies
    loglo, loghi = oracle.log_bounds(z.y)
    pi = z.x / z.y[:, None]
    if tight:
        local = oracle.local((loglo + loghi) / 2)
        xi = local.xi
    else:
        xi = np.divide(normal_policy, z.tau[:, None], out=np.zeros_like(normal_policy),
                       where=z.tau[:, None] > 1e-14)
    entropy = np.sum(xlogy(pi, pi / m.prior), 1)
    lower = np.sum(pi * loglo, 1) - entropy
    policy_upper = np.sum(pi * loghi, 1) - entropy
    upper = logsumexp(np.log(m.prior) + loghi - np.einsum('ska,sk->sa', p.B, xi), 1) + np.sum(p.b * xi, 1)
    radius = m.alpha * max(np.max(np.abs(lower - np.log(z.y))),
                           np.max(np.abs(upper - np.log(z.y)))) / (1 - m.gamma)
    policy_radius = m.alpha * max(np.max(np.abs(lower - np.log(z.y))),
                                  np.max(np.abs(policy_upper - np.log(z.y)))) / (1 - m.gamma)
    q_defect = m.alpha * max(np.max(np.abs(np.log(z.q) - loglo)), np.max(np.abs(np.log(z.q) - loghi)))
    R = np.sum(z.x * np.log(z.x / (m.prior * z.q)), 1)
    out = {'value_certificate': float(radius), 'q_defect': float(q_defect),
           'q_error_upper_bound': float(q_defect + m.gamma * radius),
           'policy_loss_upper_bound': float(radius + policy_radius),
           'raw_policy_violation': p.violation(pi), 'normalization_relative_residual': 0.,
           'entropy_scaled_violation': float(max(0., np.max(R / z.y))),
           'certificate_backup_interval_width': float(m.alpha * np.max(upper - lower)),
           'certificate_uses_local_optimizer': tight, 'policy_repair_change': 0.}
    out['selection_merit'] = out['q_error_upper_bound'] + m.alpha * out['entropy_scaled_violation']
    if not all(np.isfinite(value) for key, value in out.items() if isinstance(value, float)):
        raise FloatingPointError('Nonfinite four-block quality certificate')
    return out


def initialize(mdp, policies):
    oracle = Oracle(mdp, policies, starting_center(mdp, policies))
    ones = np.ones(mdp.n_states)
    m, _, _ = oracle.envelope(ones)
    local = oracle.local(np.log(m))
    loglo, loghi = oracle.log_bounds(ones)
    entropy = np.sum(xlogy(local.policy, local.policy / mdp.prior), 1)
    lower = mdp.alpha * (np.sum(local.policy * loglo, 1) - entropy)
    upper = mdp.alpha * (logsumexp(np.log(mdp.prior) + loghi -
        np.einsum('ska,sk->sa', policies.B, local.xi), 1) + np.sum(policies.b * local.xi, 1))
    a, b = float(lower.min()), float(upper.max())
    oracle.center += (a + b) / (2 * (1 - mdp.gamma))
    certificate = (b - a) / (2 * (1 - mdp.gamma))
    m, _, P = oracle.envelope(ones)
    z = Point(policies.bar.copy(), m, np.zeros_like(m), np.zeros(mdp.n_states))
    z = oracle.flow_reset(z, P)
    loglo, loghi = oracle.log_bounds(z.y)
    domain = Domain(oracle, z, certificate, loglo, loghi)
    # Certificate-only local normal estimate; not an extra learning block.
    normal_policy = z.tau[:, None] * local.xi
    return oracle, z, domain, normal_policy


def divergence(a, b, eta_x, eta_q, beta):
    return (float(np.sum((a.x - b.x) ** 2)) / (2 * eta_x)
            + float(np.exp(_entropy_logs(a.q, b.q)).sum()) / eta_q
            + float(np.sum((a.lam - b.lam) ** 2) + np.sum((a.tau - b.tau) ** 2)) / (2 * beta))


def train(mdp, policies, eta_x=.03, eta_q=.08, beta=.2, budget=6000,
          warm_budget=1200, log_every=500, stop_tolerance=None):
    if min(eta_x, eta_q, beta) <= 0 or budget < 20:
        raise ValueError('Invalid four-block steps or budget')
    begin = time.perf_counter()
    oracle, z, domain, normal = initialize(mdp, policies)
    initial_certificate = domain.certificate
    history, events, old_projections = [], [], []
    average, average_normal, weight = z.copy(), normal.copy(), 0.
    scale, iterations, rejects = 1., 0, 0
    frozen = warm_budget <= 0
    next_log, next_check = log_every, 100
    total_q_clips = total_dual_clips = 0
    target_reached = False

    def record(kind, point, point_normal):
        metrics = quality(oracle, point, point_normal)
        history.append({'kind': kind, 'calls': oracle.envelope_calls, 'iteration': iterations,
            'seconds': time.perf_counter() - begin, 'center': oracle.center.tolist(),
            'point': point.as_dict(), 'normal_policy': point_normal.tolist(), 'frozen': frozen, **metrics})
        return metrics

    record('initial', z, normal)
    failure = None
    try:
        while oracle.envelope_calls < budget - 8:
            if not frozen and oracle.envelope_calls >= next_check:
                metrics = quality(oracle, z, normal)
                last_warm = oracle.envelope_calls >= warm_budget
                if metrics['value_certificate'] < .7 * domain.certificate:
                    old_y = z.y
                    loglo, loghi = oracle.log_bounds(old_y)
                    xi = np.divide(normal, z.tau[:, None], out=np.zeros_like(normal), where=z.tau[:, None] > 1e-14)
                    oracle.center += mdp.alpha * np.log(old_y)
                    z = Point(z.x / old_y[:, None], z.q / old_y[:, None], z.lam.copy(), z.tau.copy())
                    loglo -= np.log(old_y)[:, None]
                    loghi -= np.log(old_y)[:, None]
                    _, _, P = oracle.envelope(z.y)
                    z = oracle.flow_reset(z, P)
                    normal = z.tau[:, None] * xi
                    old_projections.append(domain.projector.counters())
                    total_q_clips += domain.q_clips
                    total_dual_clips += domain.dual_clips
                    domain = Domain(oracle, z, metrics['value_certificate'], loglo, loghi, domain.projector.geometry)
                    events.append({'calls': oracle.envelope_calls, 'certificate': domain.certificate})
                    scale = 1.
                if last_warm:
                    frozen = True
                    average, average_normal, weight = z.copy(), normal.copy(), 0.
                    record('freeze', z, normal)
                next_check = oracle.envelope_calls + 100
            f, _, _ = oracle.operator(z)
            accepted = False
            while oracle.envelope_calls < budget - 7:
                predictor, predictor_normal = domain.prox(z, f, eta_x * scale, eta_q * scale, beta * scale)
                fp, _, _ = oracle.operator(predictor)
                nxt, next_normal = domain.prox(z, fp, eta_x * scale, eta_q * scale, beta * scale)
                lhs = sum(float(np.sum((a - b) * (p - n))) for a, b, p, n in
                          zip(fp.blocks(), f.blocks(), predictor.blocks(), nxt.blocks()))
                rhs = .9 * (divergence(predictor, z, eta_x * scale, eta_q * scale, beta * scale)
                            + divergence(nxt, predictor, eta_x * scale, eta_q * scale, beta * scale))
                if lhs <= rhs + 1e-18:
                    accepted = True
                    break
                scale *= .5
                rejects += 1
                if scale < 1e-12:
                    raise FloatingPointError('Four-block MP backtracking exhausted')
            if not accepted:
                break
            if frozen:
                weight += scale
                average = average.mixed(predictor, scale / weight)
                average_normal = average_normal * (1 - scale / weight) + predictor_normal * (scale / weight)
            z, normal = nxt, next_normal
            iterations += 1
            scale = min(10., scale * 1.03)
            if oracle.envelope_calls >= next_log and oracle.envelope_calls < budget - 9:
                record('last', z, normal)
                if frozen and weight:
                    metrics = record('average', average, average_normal)
                    if stop_tolerance is not None and metrics['value_certificate'] <= stop_tolerance:
                        target_reached = True
                        break
                next_log = oracle.envelope_calls + log_every
    except (FloatingPointError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        failure = str(exc)
    if not frozen or not weight:
        average, average_normal = z.copy(), normal.copy()
    last_quality = record('last', z, normal)
    average_quality = record('average', average, average_normal)
    old_projections.append(domain.projector.counters())
    projection_counters = {}
    for key in old_projections[0]:
        values = [item[key] for item in old_projections]
        projection_counters[key] = max(values) if ('max_' in key or key == 'projection_candidate_faces') else sum(values)
    return {'method': 'four_block_mp', 'eta_x': eta_x, 'eta_q': eta_q, 'beta': beta,
        'budget': budget, 'warm_budget': warm_budget, 'center': oracle.center.tolist(),
        'last': z.as_dict(), 'average': average.as_dict(), 'last_normal_policy': normal.tolist(),
        'average_normal_policy': average_normal.tolist(), 'last_quality': last_quality,
        'average_quality': average_quality, 'initial_certificate': initial_certificate,
        'events': events, 'history': history, 'iterations': iterations, 'backtracks': rejects,
        'frozen_average_weight': weight, 'failure': failure, 'target_reached': target_reached,
        'counters': oracle.counters() | projection_counters, 'domain': domain.as_dict(),
        'all_epoch_q_box_contacts': total_q_clips + domain.q_clips,
        'all_epoch_dual_cap_contacts': total_dual_clips + domain.dual_clips,
        'elapsed_seconds': time.perf_counter() - begin}
