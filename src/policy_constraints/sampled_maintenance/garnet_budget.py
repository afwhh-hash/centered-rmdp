"""Tune and compare three sampled constrained refinements on endpoint Q-error."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

from .large_scale import BASELINE_GRIDS, BASE_STEPS, BATCHES, PILOT, SCALES, Cursor, digest, load_start, mp_config
from .methods import CrewBudget, DRQ, MirrorProx, VarianceReducedDRQ
from .run import BASE, DR, MP, VR, context, dump, write_rows
import numpy as np


LEARNERS = {MP: MirrorProx, DR: DRQ, VR: VarianceReducedDRQ}
GARNET_CONFIG = BASE / "sampled/sampled_s30/config.json"
PLOT_BUDGETS = tuple(json.loads(GARNET_CONFIG.read_text())["evaluation_budgets"])
CAP = PLOT_BUDGETS[-1]
# Keep the maintenance VR epoch schedule. Only the five Garnet budgets are plotted.
EPOCHS = tuple(2**k for k in range(12, CAP.bit_length()))
SEEDS = {stage: list(range(first, first + n)) for stage, first, n in (
    ("batch", 211010, 6), ("step", 212010, 6), ("baselines", 213010, 6), ("test", 214010, 12))}


def make_tape(transition, seed, arms):
    """One stream of independent multinomial blocks, split at every batch boundary."""
    boundaries = {0, *EPOCHS}
    for method, config in arms:
        batch = config["batch"]
        if method == VR:
            for end in EPOCHS:
                reference_end = end - batch * config["epoch_steps"]
                boundaries.update(range(reference_end, end + 1, batch))
        else:
            boundaries.update(range(batch, CAP + 1, batch))
    edges = np.array(sorted(boundaries), dtype=np.int64)
    widths = np.diff(edges)
    bank = np.empty((len(widths), *transition.shape), dtype=np.min_scalar_type(int(widths.max())))
    probabilities = transition.reshape(-1, transition.shape[-1])
    rng = np.random.default_rng(seed)
    changes = np.r_[0, 1 + np.flatnonzero(np.diff(widths)), len(widths)]
    for low, high in zip(changes, changes[1:]):
        for i in range(low, high, 128):
            n = min(128, high - i)
            draws = rng.multinomial(int(widths[i]), probabilities, size=(n, len(probabilities)))
            bank[i:i+n] = draws.reshape(n, *transition.shape)
    total = np.zeros(transition.shape, dtype=np.int64)
    prefixes = {0: digest(total)}
    previous = 0
    for budget in EPOCHS:
        index = int(np.searchsorted(edges, budget))
        total += bank[previous:index].sum(0, dtype=np.int64)
        if not np.all(total.sum(-1) == budget):
            raise RuntimeError("Incorrect row sample count")
        prefixes[budget] = digest(total)
        previous = index
    return bank, edges, prefixes


def run_arm(method, config, initial, problem, meta, q_star, tape, is_test):
    bank, edges, prefixes = tape
    cursor = Cursor(bank, edges)
    limit = CrewBudget(problem, meta["action_cost"], meta["budget_cap"])
    learner = LEARNERS[method](problem, limit, initial, config)
    q, policy = learner.read()
    start_q_diff = float(np.max(np.abs(q - initial.q)))
    start_policy_diff = float(np.max(np.abs(policy - initial.policy)))
    if max(start_q_diff, start_policy_diff) > 2e-13:
        raise RuntimeError("Inconsistent refinement start")
    result = dict(method=method, config=config, start_q_diff=start_q_diff,
                  start_policy_diff=start_policy_diff, records=[])
    for budget in (0, *EPOCHS):
        cursor.limit = budget
        # Before a full MP update fits, its available estimate is the pilot.
        unit = 2 * config["batch"] if method == MP else config["batch"]
        spent = budget if method == VR else (budget // unit) * unit
        if spent > cursor.samples_per_row:
            try:
                learner.advance(cursor, spent - cursor.samples_per_row)
                q, policy = learner.read()
                limit.check(policy)
                if not np.all(np.isfinite(q)):
                    raise FloatingPointError("Nonfinite Q-table")
            except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
                if is_test:
                    raise
                result["failure"] = f"{type(exc).__name__} at budget {budget}: {exc}"
                return result
        if cursor.samples_per_row != spent or digest(cursor.counts) != prefixes[spent]:
            raise RuntimeError("Incorrect transition prefix")
        if budget == CAP or (is_test and budget in (0, *PLOT_BUDGETS)):
            result["records"].append(dict(budget=budget, consumed=spent, sample_hash=prefixes[spent],
                q_error=float(np.max(np.abs(q - q_star))), updates=learner.updates, calls=learner.calls))
    if cursor.samples_per_row != CAP:
        raise RuntimeError("Incomplete endpoint")
    if method == MP and learner.domain.projector.calls != 2 * learner.updates:
        raise RuntimeError("Incorrect number of MP projections")
    result["max_crew_excess"] = limit.max_violation
    if is_test:
        result["terminal_q"] = q.tolist()
    return result


def run_seed(stage, seed, arms, start_dir, output):
    path = output / stage / f"{seed}.json"
    if path.exists():
        result = json.loads(path.read_text())
        if [(r["method"], r["config"]) for r in result["runs"]] != arms:
            raise RuntimeError("Cached settings do not match the current stage")
        return result
    model, _, problem, meta, reference = context()
    initial, _ = load_start(start_dir)
    tape = make_tape(model.transition, seed, arms)
    runs = [run_arm(method, config, initial, problem, meta, reference.q, tape, stage == "test")
            for method, config in arms]
    result = dict(seed=seed, runs=runs)
    dump(path, result)
    return result


def run_stage(pool, stage, arms, start_dir, output):
    (output / stage).mkdir(exist_ok=True)
    futures = [pool.submit(run_seed, stage, seed, arms, start_dir, output) for seed in SEEDS[stage]]
    results = []
    for future in as_completed(futures):
        results.append(future.result())
        print(f"{stage}: {len(results)}/{len(futures)} streams", flush=True)
    return sorted(results, key=lambda result: result["seed"])


def choose(arms, streams):
    """Rank successful candidates by geometric mean population Q sup-error at the cap."""
    entries = []
    for i, (method, config) in enumerate(arms):
        runs = [stream["runs"][i] for stream in streams]
        if any(run["method"] != method or run["config"] != config for run in runs):
            raise RuntimeError("Inconsistent candidate order")
        entry = dict(method=method, config=config, failures=sum("failure" in run for run in runs))
        if not entry["failures"]:
            endpoints = [run["records"][-1] for run in runs]
            if any(row["budget"] != CAP or row["consumed"] != CAP for row in endpoints):
                raise RuntimeError("Invalid tuning endpoint")
            errors = [row["q_error"] for row in endpoints]
            entry["score"] = 0.0 if min(errors) == 0 else float(np.exp(np.mean(np.log(errors))))
            entry["per_stream_q_errors"] = errors
        entries.append(entry)
    selected = {}
    for method in dict(arms):
        valid = [r for r in entries if r["method"] == method and not r["failures"]]
        selected[method] = min(valid, key=lambda r: r["score"])["config"]
    return dict(streams=[s["seed"] for s in streams], selected=selected, candidates=entries)


def run(output, start_dir, workers):
    output.mkdir(parents=True, exist_ok=True)
    audit = json.loads((start_dir / "start_audit.json").read_text())
    snapshot = start_dir / "refinement_start.npz"
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != audit["snapshot_sha256"]:
        raise ValueError("The supplied pilot snapshot differs from its audit")
    seeds = [audit["pilot_seed"], *(s for group in SEEDS.values() for s in group)]
    if len(set(seeds)) != len(seeds) or CAP != 2**20 or any(b not in EPOCHS for b in PLOT_BUDGETS):
        raise ValueError("Invalid seed split or Garnet budget")
    dependencies = [Path(__file__), Path(__file__).with_name("large_scale.py"),
                    Path(__file__).with_name("methods.py"), Path(__file__).with_name("run.py"),
                    BASE/"policy_constraints/four_action/problem.py", BASE/"policy_constraints/proximal/projection.py",
                    BASE/"policy_constraints/proximal/solver.py", BASE/"rmdp/kl.py", BASE/"sampled/algorithms.py"]
    protocol = dict(methods=list(LEARNERS), metric="Population Q sup-error", selection_budget=CAP,
        criterion="Geometric mean of endpoint Q-error across all six development streams. First listed wins a tie.",
        plot_budgets=list(PLOT_BUDGETS), vr_epoch_ends=list(EPOCHS), seeds=SEEDS,
        pilot_per_pair=PILOT, pilot_sha256=audit["snapshot_sha256"], initial_q_error=audit["initial_q_error"],
        mp_batches=list(BATCHES), mp_base_steps=list(BASE_STEPS), mp_step_multipliers=list(SCALES),
        baseline_grids=BASELINE_GRIDS, numpy=np.__version__,
        sources={str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in dependencies})
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Use a new output directory for a changed protocol")
    dump(protocol_path, protocol)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def tune(stage, arms):
            choice = choose(arms, run_stage(pool, stage, arms, start_dir, output))
            dump(output / f"{stage}_selection.json", choice)
            print(f"{stage} selected {choice['selected']}", flush=True)
            return choice["selected"]

        batch = tune("batch", [(MP, mp_config(n, 1.)) for n in BATCHES])[MP]["batch"]
        selected = tune("step", [(MP, mp_config(batch, h)) for h in SCALES])
        selected.update(tune("baselines", [(m, c) for m, grid in BASELINE_GRIDS.items() for c in grid]))
        dump(output / "frozen_before_test.json", selected)
        tests = run_stage(pool, "test", list(selected.items()), start_dir, output)

    rows = [dict(seed=s["seed"], method=r["method"], **t)
            for s in tests for r in s["runs"] for t in r["records"]]
    write_rows(output / "measurements.csv", rows)
    reference = context()[-1]
    runs = [r for s in tests for r in s["runs"]]
    for r in runs:
        observed = float(np.max(np.abs(np.asarray(r["terminal_q"]) - reference.q)))
        if observed != r["records"][-1]["q_error"]:
            raise RuntimeError("Recomputed terminal Q-error differs")
    dump(output / "audit.json", dict(test_streams=len(tests), runs=len(runs),
         max_start_q_difference=max(r["start_q_diff"] for r in runs),
         max_start_policy_difference=max(r["start_policy_diff"] for r in runs),
         max_crew_excess=max(r["max_crew_excess"] for r in runs),
         reference_error_bound=reference.error_bound,
         endpoint_samples_per_pair=CAP, endpoint_including_pilot=CAP+PILOT))
