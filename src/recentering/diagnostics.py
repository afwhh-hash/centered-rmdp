"""Observe the existing reset without changing its solve or projection."""
import time
import numpy as np
from rmdp.core import Point


def reset_with_diagnostics(oracle, z, domain, job):
    begin = time.process_time()
    m, jac = oracle.envelope(z.y)
    s, a = oracle.mdp.n_states, oracle.mdp.n_actions
    jt_at = np.einsum('saj,sa->js', jac.reshape(s, a, s), oracle.mdp.prior)
    matrix = np.eye(s) - jt_at
    raw_mu, _, rank, singular = np.linalg.lstsq(matrix, oracle.c, rcond=None)
    raw_lam = oracle.mdp.prior * raw_mu[:, None]
    bound = domain.dual_bound
    mu = np.clip(raw_mu, -bound, bound)
    lam = np.clip(raw_lam, 0, bound)
    point = Point(z.y.copy(), z.q.copy(), mu, lam)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        condition = float(np.divide(singular[0], singular[-1]))
    row = dict(training_calls=job.training_calls, envelope_calls=oracle.envelope_calls,
        certificate=domain.certificate, b_over_alpha=domain.certificate/oracle.mdp.alpha,
        rank=int(rank), dimension=s, rcond='numpy_default',
        singular_max=float(singular[0]), singular_min=float(singular[-1]),
        effective_cutoff=float(np.finfo(float).eps * max(matrix.shape) * singular[0]),
        condition_number=condition if np.isfinite(condition) else None,
        dual_bound=bound, log_y_span=float(np.log(domain.y_upper)-np.log(domain.y_lower)),
        envelope_min=float(m.min()), envelope_max=float(m.max()))
    try:
        # Diagnostic failure must not silently alter the numerical algorithm.
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            eigenvalues = np.linalg.eigvals(jt_at)
            row.update(unit_eigenvalue_distance=float(np.min(np.abs(1-eigenvalues))),
                spectral_radius=float(np.max(np.abs(eigenvalues))),
                raw_dual_norm=float(max(np.max(np.abs(raw_mu)), np.max(np.abs(raw_lam)))),
                negative_multiplier_fraction=float(np.mean(raw_lam < 0)),
                raw_linear_residual=float(np.max(np.abs(matrix @ raw_mu - oracle.c))),
                mu_clipped=int(np.count_nonzero(raw_mu != mu)),
                lambda_clipped=int(np.count_nonzero(raw_lam != lam)),
                clipping_norm=float(max(np.max(np.abs(mu-raw_mu)), np.max(np.abs(lam-raw_lam)))),
                projected_y_stationarity=float(np.max(np.abs(-oracle.c+mu-jac.T @ lam.ravel()))),
                projected_q_stationarity=float(np.max(np.abs(lam-oracle.mdp.prior*mu[:, None]))))
    except np.linalg.LinAlgError as exc:
        row['diagnostic_error'] = str(exc)
    row['cpu_seconds'] = time.process_time() - begin
    job.reset_diagnostics.append(row)
    return point
