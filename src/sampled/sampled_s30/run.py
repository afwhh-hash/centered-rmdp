"""Candidate metadata and the development ranking rule."""
import numpy as np


def parameters(config, method, candidate, split):
    return config["candidates"][method][candidate].copy()


def task(config, split, method, candidate, model_seed, data_seed):
    return {"id": f"{split}--m{model_seed}--{method}--c{candidate}--s{data_seed}",
            "split": split, "case_id": config["case"]["id"], "method": method,
            "candidate": candidate, "model_seed": model_seed, "data_seed": data_seed,
            "parameters": parameters(config, method, candidate, split),
            "budgets": [config["screen_budget"]] if split == "screen" else config["evaluation_budgets"]}


def ranking(rows, method, indices, expected_replicates):
    if any(r["task"]["split"] not in ("screen", "confirmation") for r in rows):
        raise ValueError("Evaluation outcomes cannot select parameters")
    ranked = []
    for candidate in indices:
        group = [r for r in rows if r["task"]["candidate"] == candidate]
        if len(group) != expected_replicates:
            raise ValueError("Incomplete development replicate set")
        good = [r for r in group if r["status"] == "completed" and r["checkpoints"]]
        entry = {"candidate": candidate, "failures": len(group) - len(good), "replicates": len(group)}
        errors = [r["checkpoints"][-1]["q_error"] for r in good]
        score = float(np.mean(np.log(np.maximum(errors, 1e-15)))) if errors else 1e100
        entry.update(mean_log_q_error=score, median_q_error=float(np.median(errors)) if errors else None)
        entry["rank_key"] = [entry["failures"], score, candidate]
        ranked.append(entry)
    return sorted(ranked, key=lambda r: r["rank_key"])
