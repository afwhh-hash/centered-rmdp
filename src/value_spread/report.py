"""Independent endpoint checks and a compact report for the paired sweep."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from rmdp.core import Point, bellman, recover



def require(condition, message):
    if not condition:
        raise RuntimeError(f"Audit failed: {message}")


def q_residual(mdp, q):
    values = mdp.alpha * logsumexp(np.log(mdp.prior) + q / mdp.alpha, axis=1)
    _, backup = bellman(mdp, values)
    return float(np.max(np.abs(backup - q))) / (1. - mdp.gamma)


def check_warm(mdp, warm, reference_v, key):
    center = np.asarray(warm["center"])
    certificate = warm["certificate"]
    center_error = float(np.max(np.abs(center - reference_v)))
    if certificate is not None:
        updated, _ = bellman(mdp, center)
        recalculated = np.max(np.abs(updated - center)) / (1. - mdp.gamma)
        require(recalculated <= certificate + 1e-8, f"{key} center bound")
        require(center_error <= certificate + 1e-8, f"{key} center error")
    handoff_residual = None
    if warm["valid"]:
        meta = Path(warm["snapshot"])
        with np.load(meta.with_suffix(".npz")) as snapshot:
            require(np.array_equal(snapshot["center"], center), f"{key} warm center coordinates")
            point = Point(*(snapshot[f"point_{name}"] for name in ("y", "q", "mu", "lam")))
            handoff_residual = q_residual(mdp, recover(mdp, center, point)["q"])
    return center_error, handoff_residual
