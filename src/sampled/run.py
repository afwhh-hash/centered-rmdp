"""Population metrics and checkpoint serialization."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import numpy as np
from rmdp.core import evaluate_policy
from .algorithms import read_policy, robust_target

def utc():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def save_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def population_metrics(model, problem, reference, q):
    """Evaluation only: none of these values enters any training update."""
    policy = read_policy(problem, q)
    target = robust_target(problem, model.transition, q)
    values = evaluate_policy(model, policy, tolerance=1e-10)
    loss = float(np.max(reference["v"] - values))
    metrics = {"q_error": float(np.max(np.abs(q - reference["q"]))),
               "q_residual_certificate": float(np.max(np.abs(target - q)) / (1 - problem.gamma)),
               "policy_loss_raw": loss, "policy_loss": max(0.0, loss)}
    if not np.all(np.isfinite(list(metrics.values()))) or not np.all(np.isfinite(policy)):
        raise FloatingPointError("Nonfinite population evaluation")
    return metrics, policy
