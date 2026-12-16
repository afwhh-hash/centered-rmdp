"""Model-specific random stream identities."""
import hashlib
import json


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sampling_seed(case, model_seed, data_seed):
    # Radius/alpha/gamma are excluded so paired parameter cases reuse uniforms.
    key = {k: case[k] for k in ("family", "states", "actions", "branching", "rare_probability") if k in case}
    return int(canonical_hash({"model": key, "model_seed": model_seed, "data_seed": data_seed})[:16], 16)
