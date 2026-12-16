"""Batched exact KL-ball transition minimization.

For each row this solves ``min p @ v + kappa * KL(p || nominal)``
subject to ``KL(p || nominal) <= radius``.  Zero nominal probabilities
remain zero: the routine never adds pseudocounts.  The scalar dual equation
is solved to floating-point accuracy, not with an optimization package.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KLResult:
    """Row-wise optima and witnesses for the KL inner problem.

    ``temperature`` is the total tilt temperature, i.e. ``kappa`` plus the
    nonnegative multiplier of the KL constraint.  It is infinity for a
    zero-radius ball and zero for an unsmoothed, saturated ball.
    """

    value: np.ndarray
    probabilities: np.ndarray
    kl: np.ndarray
    temperature: np.ndarray


def _tilt(log_nominal, nominal, log_costs, log_temperature):
    """Exponential tilt and accurate KL, with costs shifted to have min 0."""
    # A difference of 2048 already annihilates a non-minimizer, even when
    # the nominal mass of a minimizer is the smallest positive float.
    # Clipping far beyond that prevents overflow for very small temperatures.
    scaled_costs = np.exp(
        np.minimum(log_costs - log_temperature[:, None], np.log(1.0e6))
    )
    logits = log_nominal - scaled_costs
    shift = np.max(logits, axis=1)
    weights = np.exp(logits - shift[:, None])
    normalizer = np.sum(weights, axis=1)
    probabilities = weights / normalizer[:, None]
    log_z = shift + np.log(normalizer)
    log_ratio = -scaled_costs - log_z[:, None]

    # KL = sum nominal * [exp(x)*x - exp(x) + 1].  The Taylor form
    # avoids cancellation near nominal (in particular for tiny radii).
    terms = probabilities * log_ratio - probabilities + nominal
    small = np.abs(log_ratio) < 1.0e-3
    x = log_ratio[small]
    terms[small] = nominal[small] * x * x * (
        0.5 + x * (1.0 / 3.0 + x * (1.0 / 8.0 + x / 30.0))
    )
    divergence = np.maximum(np.sum(terms, axis=1), 0.0)
    return probabilities, divergence


def solve_kl_rows(nominal, values, radius, kappa=0.0):
    """Solve a batch of KL-ball inner problems using exponential tilts.

    Parameters
    ----------
    nominal : array_like, shape (N, S)
        Nonnegative, finite probability rows (each sums to one).
    values : array_like, shape (S,) or (N, S)
        Finite continuation values; a one-dimensional vector is shared.
    radius : float or array_like, shape (N,)
        Nonnegative KL radii; positive infinity allows the whole support.
    kappa : float, default 0
        Nonnegative, finite transition-entropy penalty.

    Returns
    -------
    KLResult
        The *penalized* objective, optimizer, divergence, and temperature.
        With ``kappa == 0`` and a saturated ball, ties are resolved by
        conditioning the nominal law on all minimizing supported states.

    Notes
    -----
    Bisection takes 44 vectorized iterations only on rows whose constraint
    binds.  It is performed in log temperature to handle small value gaps
    without losing accuracy.  Apart from input validation, all rows are
    processed together; no per-row optimizer is invoked.
    """
    p0 = np.asarray(nominal, dtype=float)
    if p0.ndim != 2 or min(p0.shape) == 0:
        raise ValueError("nominal must have nonempty shape (N, S)")
    if not np.all(np.isfinite(p0)) or np.any(p0 < 0):
        raise ValueError("nominal probabilities must be finite and nonnegative")
    row_sums = p0.sum(axis=1)
    if not np.allclose(row_sums, 1.0, rtol=0.0, atol=1.0e-10):
        raise ValueError("each nominal probability row must sum to one")
    # Remove only floating-point normalization drift, preserving support.
    p0 = p0 / row_sums[:, None]
    n, states = p0.shape
    v = np.asarray(values, dtype=float)
    if v.shape == (states,):
        v = np.broadcast_to(v, p0.shape)
    elif v.shape != p0.shape:
        raise ValueError("values must have shape (S,) or (N, S)")
    if not np.all(np.isfinite(v)):
        raise ValueError("values must be finite")
    radii = np.asarray(radius, dtype=float)
    if radii.ndim == 0:
        radii = np.full(n, radii.item())
    elif radii.shape != (n,):
        raise ValueError("radius must be a scalar or have shape (N,)")
    if np.any(np.isnan(radii)) or np.any(radii < 0):
        raise ValueError("radius must be nonnegative and not NaN")
    if not np.isscalar(kappa) or not np.isfinite(kappa) or kappa < 0:
        raise ValueError("kappa must be a finite nonnegative scalar")
    kappa = float(kappa)

    support = p0 > 0
    minimum = np.min(np.where(support, v, np.inf), axis=1)
    maximum = np.max(np.where(support, v, -np.inf), axis=1)
    span = maximum - minimum
    if not np.all(np.isfinite(span)):
        raise ValueError("the supported value range must be finite")
    minimizers = support & (v == minimum[:, None])
    minimum_mass = np.sum(np.where(minimizers, p0, 0.0), axis=1)
    saturation = -np.log(minimum_mass)

    probabilities = p0.copy()
    divergences = np.zeros(n)
    temperatures = np.full(n, kappa)
    temperatures[radii == 0] = np.inf
    nonconstant = (span > 0) & (radii > 0)

    if kappa == 0:
        saturated = nonconstant & (radii >= saturation)
        probabilities[saturated] = (
            p0[saturated] * minimizers[saturated]
            / minimum_mass[saturated, None]
        )
        divergences[saturated] = saturation[saturated]
        active = nonconstant & ~saturated
    else:
        active = nonconstant.copy()

    indices = np.flatnonzero(active)
    if indices.size:
        nominal_active = p0[indices]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_nominal = np.log(nominal_active)
            costs = (v[indices] - minimum[indices, None]) / span[indices, None]
            # Unsupported values have no influence, including on bracketing.
            costs = np.where(support[indices], costs, 0.0)
            log_costs = np.log(costs)
        if kappa > 0:
            log_kappa = np.log(kappa) - np.log(span[indices])
            pk, dk = _tilt(log_nominal, nominal_active, log_costs, log_kappa)
            probabilities[indices] = pk
            divergences[indices] = dk
            binding = dk > radii[indices]
            indices = indices[binding]
            nominal_active = nominal_active[binding]
            log_nominal = log_nominal[binding]
            log_costs = log_costs[binding]
            lower = log_kappa[binding]
        else:
            # This lower temperature numerically conditions on the entire
            # minimizing face, even for tiny positive value differences.
            positive_log_costs = np.where(np.isfinite(log_costs), log_costs, np.inf)
            lower = np.min(positive_log_costs, axis=1) - np.log(2048.0)

        if indices.size:
            # For a value range of 1, KL(tilt_eta || nominal) <= 1/(8 eta^2).
            # A factor of two supplies margin against roundoff.
            upper = np.log(2.0) - 0.5 * (np.log(8.0) + np.log(radii[indices]))
            upper = np.maximum(upper, lower + np.log(2.0))
            for _ in range(44):
                middle = 0.5 * (lower + upper)
                _, divergence = _tilt(log_nominal, nominal_active, log_costs, middle)
                infeasible = divergence > radii[indices]
                lower = np.where(infeasible, middle, lower)
                upper = np.where(infeasible, upper, middle)
            p, d = _tilt(log_nominal, nominal_active, log_costs, upper)
            probabilities[indices] = p
            divergences[indices] = d
            with np.errstate(over="ignore"):
                temperatures[indices] = np.exp(upper + np.log(span[indices]))

    objectives = np.sum(probabilities * v, axis=1) + kappa * divergences
    return KLResult(objectives, probabilities, divergences, temperatures)
