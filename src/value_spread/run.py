"""Calibrate on development models and time the held-out comparison serially."""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import hashlib
from pathlib import Path
import platform
import shutil
import time

import clarabel
import numpy as np
import scipy

from conic.conic import solve_conic
from centered.conic_centered import solve_centered_conic
from centered.suffix import prepare_warm, refine_snapshot
from recentering.common import clean, read, utc, write

from . import design


ROOT = Path(__file__).resolve().parents[1]


def put_status(out, phase, done, total, **extra):
    write(out / "status.json", dict(phase=phase, done=done, total=total,
                                    updated_utc=utc(), **extra))


def warm_trial(task, *, mdp=None):
    directory = task["directory"]
    record_file = directory / "trial.json"
    if record_file.exists():
        return read(record_file)
    if mdp is None:
        mdp, _ = design.make_model(task["gap"], task["seed"])
    prefix_file = directory / "prefix.json"
    if prefix_file.exists():
        prefix = read(prefix_file)
    else:
        start = task["start"]
        if start != "midpoint":
            raise ValueError("This experiment uses the scalar midpoint")
        prefix = dict(center=design.initial_center(mdp), certificate=None, backups=0, calls=0,
                      elapsed_seconds=0.)
        write(prefix_file, prefix)

    stage = directory / "adaptive"
    result_file = stage / "warm_result.json"
    if result_file.exists():
        result = read(result_file)
    else:
        restart_options = {key: task[key] for key in
                           ("stall_window_queries", "restart_step_multipliers",
                            "zero_coarse_duals", "coarse_log_step_cap",
                            "relative_coarse_step_cap") if key in task}
        result = prepare_warm(
            mdp, task["steps"], task["calls"] - prefix["calls"],
            max(.001, task["seconds"] - prefix["elapsed_seconds"]), stage,
            initial_center=prefix["center"], target_b_over_alpha=task.get("target_b_over_alpha", design.WARM_TARGET),
            phase_steps=task.get("phase_steps"),
            normalize_coarse_steps=task.get("normalize_coarse_steps", False),
            check_gradient_headroom=task.get("check_gradient_headroom", True),
            **restart_options,
        )
    terminal = result.get("snapshots", {}).get("terminal")
    valid = bool(result.get("checks_passed") and terminal and read(terminal)["checks_passed"])
    center = result.get("center", prefix["center"])
    certificate = result["certificate"] if "center" in result else prefix["certificate"]
    row = dict(
        candidate=task["candidate"], gap=task["gap"], seed=task["seed"],
        start=task["start"], steps=task["steps"], center=center, certificate=certificate,
        valid=valid, hit=bool(valid and result["target_reached"]),
        endpoint=None if not valid else certificate / mdp.alpha,
        status=result["status"], stop_reason=result["stop_reason"],
        numerical_stop=result.get("numerical_stop"), snapshot=terminal if valid else None,
        calls=prefix["calls"] + result["training_calls"],
        elapsed_seconds=prefix["elapsed_seconds"] + result["elapsed_seconds"],
        prefix_calls=prefix["calls"], prefix_backups=prefix["backups"],
        prefix_certificate=prefix["certificate"], prefix_seconds=prefix["elapsed_seconds"],
        adaptive_seconds=result["elapsed_seconds"], adaptive_calls=result["training_calls"],
        recenterings=len(result.get("recenterings", [])), warm_result=result_file,
        initial_certificate=result.get("initial_certificate"),
        phase_steps=task.get("phase_steps"),
        phase_changes=result.get("phase_changes", []),
    )
    write(record_file, row)
    return clean(row)


def ref_trial(task, *, mdp=None):
    file = task["directory"] / "trial.json"
    if file.exists():
        return read(file)
    warm = task["warm"]
    if mdp is None:
        mdp, _ = design.make_model(task["gap"], task["seed"])
    if warm["valid"] and (warm["hit"] or not task.get("require_warm_target", False)):
        def refine(steps, calls, seconds):
            return refine_snapshot(
                mdp, warm["snapshot"], task["method"], steps, calls, seconds,
                design.TARGET, check_every=design.CHECK_EVERY, check_rule=task["check_rule"], suffix=4 if task["method"]=="oe" else 2,
            )

        fallback = task.get("fallback_steps")
        first_budget = min(task.get("first_calls", task["calls"]), task["calls"])
        result = refine(task["steps"], first_budget, task["seconds"])
        remaining_calls = task["calls"] - result["calls"]
        remaining_seconds = task["seconds"] - result["elapsed_seconds"]
        if fallback and not result["accepted"] and remaining_calls >= 3 and remaining_seconds > 0.:
            first = result
            second = refine(fallback, remaining_calls, remaining_seconds)
            attempts = [first, second]
            selected = min(range(len(attempts)), key=lambda index: (not attempts[index]["accepted"],
                           float("inf") if attempts[index]["q_certificate"] is None
                           else attempts[index]["q_certificate"]))
            result = attempts[selected]
            aggregate = {key: sum(attempt[key] for attempt in attempts)
                         for key in ("calls", "elapsed_seconds", "wall_seconds", "cpu_seconds",
                                     "setup_seconds", "optimization_seconds", "verification_seconds",
                                     "screening_seconds", "checks_skipped_by_screen")}
            result = dict(result, selected_attempt=selected+1, **aggregate)
            result["pipeline_calls"] = warm["adaptive_calls"] + result["calls"]
            result["max_calls"], result["max_seconds"] = task["calls"], task["seconds"]
            result["counters"] = {key: sum(attempt["counters"][key] for attempt in attempts)
                                  for key in result["counters"]}
            result["attempts"] = [{key: attempt[key] for key in
                                   ("steps", "calls", "status", "accepted", "q_certificate", "iterations")}
                                  for attempt in attempts]
    else:
        result = dict(status="warm_failed", accepted=False, q_certificate=None,
                      calls=0, elapsed_seconds=0., iterations=0, q=None, history=[])
    row = dict(candidate=task["candidate"], gap=task["gap"], seed=task["seed"],
               method=task["method"], steps=task["steps"], source_warm=warm["warm_result"],
               hit=result["accepted"], endpoint=result["q_certificate"], calls=result["calls"],
               elapsed_seconds=result["elapsed_seconds"], status=result["status"], result=result)
    write(file, row)
    return clean(row)


def timed_conic(mdp, cap, tolerance, center=None, certificate=None, *,
                scaling="midpoint", row_local_offsets=True):
    start = time.perf_counter()
    try:
        if center is None:
            return solve_conic(mdp, scaling=scaling, tolerance=tolerance,
                               max_seconds=cap, target=design.TARGET)
        return solve_centered_conic(
            mdp, center, certificate, design.TARGET, tolerance=tolerance,
            max_seconds=cap, row_local_offsets=row_local_offsets,
        )
    except (FloatingPointError, OverflowError, ValueError, RuntimeError) as error:
        assembly_guard = isinstance(error, FloatingPointError) and "safe exponential range" in str(error)
        return dict(solver_status="assembly_guard" if assembly_guard else "numerical_failure", failure=str(error),
                    accepted=False, q=None, elapsed_seconds=time.perf_counter() - start)


def persist_design(out, cfg):
    file = out / "design.json"
    sources = []
    for dirname in ("value_spread", "rmdp", "centered", "recentering", "conic"):
        sources.extend(sorted((ROOT / dirname).glob("*.py")))
    hashes = {str(source.relative_to(ROOT)): hashlib.sha256(source.read_bytes()).hexdigest()
              for source in sources}
    cfg.update(source_sha256=hashes,
               versions=dict(python=platform.python_version(), numpy=np.__version__,
                             scipy=scipy.__version__, clarabel=clarabel.__version__,
                             host=platform.platform()))
    if file.exists():
        if clean(cfg) != read(file):
            raise RuntimeError("Run design or source changed; choose a fresh output directory")
    else:
        for source in sources:
            dst = out / "source_snapshot" / source.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dst)
        write(file, cfg)
    return cfg
