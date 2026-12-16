"""Euclidean projection on tiny statewise polytopes, with checked KKT faces.

For four actions, enumerate linearly independent active faces once. Cached
faces normally solve subsequent projections directly; finite enumeration is
the fallback. No nonlinear policy optimization is called by the prox.
"""
from itertools import combinations
import time
import numpy as np


class Geometry:
    def __init__(self, normals):
        self.G = np.asarray(normals, float).copy()
        S, M, A = self.G.shape
        if A > 6:
            raise ValueError('Finite-face projection is intended for small action sets')
        self.norms = np.linalg.norm(self.G, axis=2)
        if np.any(self.norms == 0):
            raise ValueError('Remove zero constraint normals first')
        self.G /= self.norms[:, :, None]
        self.faces = [()] + [c for size in range(1, A + 1) for c in combinations(range(M), size)]
        F = len(self.faces)
        self.rows = np.full((F, A), -1, dtype=int)
        self.W = np.zeros((F, S, A, A))
        self.inverse = np.zeros((F, S, A, A))
        self.D = np.zeros_like(self.W)
        self.valid = np.zeros((F, S), dtype=bool)
        self.valid[0] = True
        for f, indices in enumerate(self.faces[1:], 1):
            k = len(indices)
            self.rows[f, :k] = indices
            W = self.G[:, indices, :]
            gram = np.einsum('sia,sja->sij', W, W)
            eigenvalues = np.linalg.eigvalsh(gram)
            valid = eigenvalues[:, 0] > 1e-12 * eigenvalues[:, -1]
            self.valid[f] = valid
            self.W[f, :, :k] = W
            inverse = np.zeros_like(gram)
            inverse[valid] = np.linalg.inv(gram[valid])
            self.inverse[f, :, :k, :k] = inverse
            self.D[f, :, :k] = np.einsum('sij,sja->sia', inverse, W)


class Projector:
    def __init__(self, normals, rhs, interior, policy_rows, geometry=None):
        begin = time.perf_counter()
        self.geometry = Geometry(normals) if geometry is None else geometry
        if not np.allclose(self.geometry.G * self.geometry.norms[:, :, None], normals,
                           rtol=1e-13, atol=1e-13):
            raise ValueError('Cannot reuse geometry with different normals')
        self.G = self.geometry.G
        self.h = np.asarray(rhs, float) / self.geometry.norms
        self.interior = np.asarray(interior, float).copy()
        self.slack = self.h - np.einsum('sma,sa->sm', self.G, self.interior)
        if np.any(self.slack <= 0):
            raise ValueError('Projection requires a strict interior roundoff witness')
        F, S, A, _ = self.geometry.W.shape
        selected = np.zeros((F, S, A))
        for f, indices in enumerate(self.geometry.faces[1:], 1):
            selected[f, :, :len(indices)] = self.h[:, indices]
        self.offset = np.einsum('fsij,fsj->fsi', self.geometry.inverse, selected)
        self.face = np.zeros(S, dtype=int)
        self.policy_rows = np.asarray(policy_rows, int)
        self.calls = self.cached_rows = self.enumerated_rows = 0
        self.seconds = 0.
        self.setup_seconds = time.perf_counter() - begin
        self.max_violation = self.max_kkt = self.max_roundoff_correction = 0.
        self.max_complementarity = self.max_policy_violation = self.max_normalization_error = 0.

    def project(self, vector):
        begin = time.perf_counter()
        v = np.asarray(vector, float)
        S, A = v.shape
        states = np.arange(S)
        geometry = self.geometry
        W = geometry.W[self.face, states]
        D = geometry.D[self.face, states]
        multipliers = np.einsum('sia,sa->si', D, v) - self.offset[self.face, states]
        answer = v - np.einsum('sia,si->sa', W, multipliers)
        scale = 1 + np.max(np.abs(v), axis=1) + np.max(np.abs(self.h), axis=1)
        tolerance = 64 * np.finfo(float).eps * scale
        violations = np.einsum('sma,sa->sm', self.G, answer) - self.h
        valid = (geometry.valid[self.face, states] & (multipliers.min(1) >= -tolerance)
                 & (violations.max(1) <= tolerance))
        self.cached_rows += int(valid.sum())
        pending = np.flatnonzero(~valid)
        self.enumerated_rows += len(pending)
        if len(pending):
            dual = np.einsum('fnia,na->fni', geometry.D[:, pending], v[pending]) - self.offset[:, pending]
            candidates = v[None, pending] - np.einsum('fnia,fni->fna', geometry.W[:, pending], dual)
            violations = np.einsum('nma,fna->fnm', self.G[pending], candidates) - self.h[None, pending]
            feasible = (geometry.valid[:, pending] & (dual.min(2) >= -tolerance[None, pending])
                        & (violations.max(2) <= tolerance[None, pending]))
            distance = np.sum((candidates - v[None, pending]) ** 2, axis=2)
            distance[~feasible] = np.inf
            best = np.argmin(distance, axis=0)
            if np.any(~np.isfinite(distance[best, np.arange(len(pending))])):
                raise FloatingPointError('No KKT-certified projection face found')
            answer[pending] = candidates[best, np.arange(len(pending))]
            multipliers[pending] = dual[best, np.arange(len(pending))]
            self.face[pending] = best
        # Restore exact halfspace feasibility after floating-point cancellation,
        # especially when a positive lower bound is far smaller than machine eps.
        before = answer.copy()
        violation = np.maximum(np.einsum('sma,sa->sm', self.G, answer) - self.h, 0.)
        theta = np.max(violation / (self.slack + violation), axis=1)
        theta = np.where(theta > 0, np.minimum(1., theta + 8 * np.finfo(float).eps), 0.)
        answer = (1 - theta[:, None]) * answer + theta[:, None] * self.interior
        self.max_roundoff_correction = max(self.max_roundoff_correction, float(np.max(np.abs(answer - before))))
        W = geometry.W[self.face, states]
        stationarity = answer - v + np.einsum('sia,si->sa', W, multipliers)
        self.max_kkt = max(self.max_kkt, float(np.max(np.abs(stationarity))),
                           float(max(0., -multipliers.min())))
        violation = np.einsum('sma,sa->sm', self.G, answer) - self.h
        self.max_violation = max(self.max_violation, float(max(0., violation.max())))
        if np.any(violation > 4 * tolerance[:, None]):
            raise FloatingPointError('Projection roundoff restoration failed')
        full_dual = np.zeros_like(self.h)
        for j in range(A):
            rows = geometry.rows[self.face, j]
            keep = rows >= 0
            full_dual[states[keep], rows[keep]] = np.maximum(multipliers[keep, j], 0.)
        policy_dual = full_dual[:, self.policy_rows] / geometry.norms[:, self.policy_rows]
        self.max_complementarity = max(self.max_complementarity, float(np.max(np.abs(full_dual * violation))))
        mass = answer.sum(1)
        policy_residual = (np.einsum('ska,sa->sk', self.G[:, self.policy_rows], answer)
                           * geometry.norms[:, self.policy_rows] / mass[:, None])
        self.max_policy_violation = max(self.max_policy_violation, float(max(0., policy_residual.max())))
        self.max_normalization_error = max(self.max_normalization_error,
            float(np.max(np.abs((answer / mass[:, None]).sum(1) - 1))))
        self.calls += 1
        self.seconds += time.perf_counter() - begin
        return answer, policy_dual

    def counters(self):
        return {'projection_calls': self.calls, 'projection_state_qps': self.calls * len(self.face),
                'projection_cached_rows': self.cached_rows, 'projection_enumerated_rows': self.enumerated_rows,
                'projection_seconds': self.seconds, 'projection_setup_seconds': self.setup_seconds,
                'projection_max_feasibility_residual': self.max_violation,
                'projection_max_stationarity_residual': self.max_kkt,
                'projection_max_complementarity_residual': self.max_complementarity,
                'projection_max_policy_violation': self.max_policy_violation,
                'projection_max_policy_normalization_error': self.max_normalization_error,
                'projection_max_roundoff_correction': self.max_roundoff_correction,
                'projection_candidate_faces': len(self.geometry.faces)}
