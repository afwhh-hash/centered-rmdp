"""Run paired empirical transition samples on an independently scored model."""
import json
import numpy as np
import time
import traceback
from rmdp.kl import solve_kl_rows
from ..algorithms import PairedSampler, Problem, StochasticMP, make_trainer
from ..design import sampling_seed
from ..run import read_json, write_json, save_arrays, population_metrics, utc


def trial(output, bundle, task):
    model, warm, reference, metadata, _ = bundle
    folder = output/"jobs"/task["id"]
    if (folder/"result.json").exists():
        saved = read_json(folder/"result.json")
        if saved["task"] != task:
            raise ValueError("Existing task differs")
        return saved
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder/"task.json", task)
    attempts = folder/"attempts"
    attempts.mkdir(exist_ok=True)
    prior_attempts = [str(p.relative_to(output)) for p in sorted(attempts.glob("attempt-*"))]
    attempt = attempts/f"attempt-{len(prior_attempts)+1:04d}"
    attempt.mkdir()
    result = {"task": task, "status": "running", "created_utc": utc(),
        "initial_metrics": metadata["initial_metrics"], "setup_qc_metrics": metadata["setup_qc_metrics"],
        "shared_setup": metadata["setup"], "setup_exact_kl_row_solves": metadata["setup_exact_kl_row_solves"],
        "attempt": str(attempt.relative_to(output)), "prior_attempts": prior_attempts,
        "checkpoints": []}
    write_json(attempt/"progress.json", result)
    problem = Problem.from_model(model)
    sampler = PairedSampler(model.transition, sampling_seed(metadata["case"], metadata["model_seed"], task["data_seed"]))
    trainer = None
    evaluation_seconds = 0.
    try:
        trainer = make_trainer(task["method"], problem, sampler, warm, task["parameters"])
        for checkpoint in task["budgets"]:
            trainer.advance(checkpoint)
            if sampler.samples_per_row != checkpoint:
                raise ValueError("Sample budget not exhausted exactly")
            q = trainer.q.copy()
            begin = time.perf_counter()
            metrics, policy = population_metrics(model, problem, reference, q)
            counts = trainer.accounting()
            row = {"checkpoint": checkpoint, **counts, **metrics,
                "wall_seconds_with_setup": counts["wall_seconds"]+metadata["setup"]["setup_wall_seconds"],
                "cpu_seconds_with_setup": counts["cpu_seconds"]+metadata["setup"]["setup_cpu_seconds"],
                "q_improvement_factor": metadata["initial_metrics"]["q_error"]/max(metrics["q_error"], 1e-15),
                "q_better_than_setup_qc": metrics["q_error"] < metadata["setup_qc_metrics"]["q_error"],
                "policy_better_than_setup_qc": metrics["policy_loss"] < metadata["setup_qc_metrics"]["policy_loss"]}
            arrays = {"q": q, "policy": policy}
            if isinstance(trainer, StochasticMP):
                average = trainer.total.scaled(1/trainer.work.updates)
                if not warm.domain.contains(trainer.z) or not warm.domain.contains(average):
                    raise ValueError("Saved MP readout outside certified domain")
                values = warm.center+model.alpha*np.log(average.y)
                inner = solve_kl_rows(model.transition.reshape(-1, model.n_states), values, model.radius.ravel())
                row.update(population_minimum_temperature_at_average_y=float(inner.temperature.min()),
                    last_q_error=float(np.max(np.abs(warm.center[:, None]+model.alpha*np.log(trainer.z.q)-reference["q"]))),
                    y_boundary_fraction=float(np.mean(np.isclose(trainer.z.y, warm.domain.y_lower)|np.isclose(trainer.z.y, warm.domain.y_upper))))
                arrays.update(y=trainer.z.y, lifted_q=trainer.z.q, mu=trainer.z.mu, lam=trainer.z.lam,
                              average_y=average.y, average_lifted_q=average.q)
            evaluation_seconds += time.perf_counter()-begin
            row["evaluation_only_seconds"] = evaluation_seconds
            save_arrays(attempt/f"checkpoint-{checkpoint}.npz", **arrays)
            result["checkpoints"].append(row)
            write_json(attempt/"progress.json", result)
        result["status"] = "completed"
    except Exception as error:
        result.update(status="failed", error=str(error), traceback=traceback.format_exc())
    result["finished_utc"] = utc()
    write_json(attempt/"result.json", result)
    write_json(folder/"result.json", result)
    last = result["checkpoints"][-1] if result["checkpoints"] else {}
    print(json.dumps({"job": task["id"], "status": result["status"],
        "q_error": last.get("q_error"), "seconds": last.get("wall_seconds")}), flush=True)
    return result
