"""Explicit-config warm and refinement stages for reward-scaled calibration.

No reference solution enters these updates or stopping rules. Persistent warm
snapshots permit development refinement candidates to reuse exactly the same
warm state; their calibration investment is accounted separately by the runner.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from rmdp.core import (Domain, Point, SaddleOracle, bellman, build_domain,
                       prox, recover)
from rmdp.comparison import domain_contains_relative
from recentering.common import Deadline, read, write
from .warm import run_warm


RESTART_MULTIPLIERS = [[.25, .25], [.25, 1.], [1., .25],
                       [.25, 4.], [4., .25], [.0625, .0625]]


class _Job:
    def __init__(self, directory, task, deadline, progress_callback=None):
        self.directory = Path(directory)
        self.task = task
        self.deadline = deadline
        self.training_calls = 0
        self.reset_diagnostics = []
        self.progress_callback = progress_callback

    def check_deadline(self):
        if time.perf_counter() >= self.deadline:
            raise Deadline("scaled-saddle wall limit")

    def progress(self, **data):
        self.check_deadline()
        if self.progress_callback is not None:
            self.progress_callback(data)


def _positive_seconds(max_seconds):
    if not np.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("max_seconds must be finite and positive")


def _budget(budget, minimum=3):
    if (isinstance(budget, bool) or not isinstance(budget, (int, np.integer))
            or budget < minimum):
        raise ValueError(f"budget must be an integer >= {minimum}")


def prepare_warm(mdp, steps, budget, max_seconds, directory,
                 initial_center=None, progress_callback=None,
                 target_b_over_alpha=.1, *, phase_steps=None,
                 normalize_coarse_steps=False, check_gradient_headroom=True,
                 stall_window_queries=1000, restart_step_multipliers=RESTART_MULTIPLIERS,
                 zero_coarse_duals=False, coarse_log_step_cap=None, relative_coarse_step_cap=None):
    """Run the restart warm loop with explicit steps.

    ``initial_center=None`` selects the project's ordinary initial center.
    An explicit center must be computed without an evaluation reference by the
    caller; no environment-family metadata is altered. All initialization,
    updates, resets and recenterings are charged by the copied warm loop.
    ``directory`` owns persistent snapshots and a warm_result.json record.
    Optional phase_steps gives one pair for each band of b/alpha:
    above 1, between 0.5 and 1, and at most 0.5.
    The coarse primal step can be normalized by the envelope at y=1.
    Per-iterate finite arithmetic checks remain active in either box mode.
    Setting zero_coarse_duals initializes the dual blocks to zero above alpha.
    A positive coarse_log_step_cap bounds each coarse primal log-coordinate
    update using the current OE direction before the box projection.
    A relative_coarse_step_cap caps the two primal blocks coordinatewise and
    weights dual steps by the reciprocal logarithmic mean of one and their
    envelope scale at the accepted center.
    """
    _budget(budget)
    _positive_seconds(max_seconds)
    if not np.isfinite(target_b_over_alpha) or target_b_over_alpha <= 0:
        raise ValueError("target_b_over_alpha must be finite and positive")
    if phase_steps is not None and (len(phase_steps) != 3 or any(
            set(pair) != {"eta", "beta"} or not all(np.isfinite(v) and v > 0 for v in pair.values())
            for pair in phase_steps)):
        raise ValueError("phase_steps requires three positive finite eta/beta pairs")
    if normalize_coarse_steps and phase_steps is None:
        raise ValueError("coarse normalization requires phase_steps")
    if coarse_log_step_cap is not None and (
            phase_steps is None or not np.isfinite(coarse_log_step_cap) or coarse_log_step_cap <= 0):
        raise ValueError("coarse_log_step_cap requires phase_steps and a positive finite cap")
    if relative_coarse_step_cap is not None and (
            phase_steps is None or coarse_log_step_cap is not None
            or not np.isfinite(relative_coarse_step_cap) or relative_coarse_step_cap <= 0):
        raise ValueError("relative_coarse_step_cap requires phase steps and one positive finite cap")
    begin, cpu_begin = time.perf_counter(), time.process_time()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/"warm_result.json").exists():
        raise FileExistsError("Refusing to overwrite a completed warm stage")
    task = dict(budget=int(budget), short_budget=int(budget), controller="restart",
                steps=dict(steps), domain_xi=.15, log_every=250,
                warm_config=dict(target_b_over_alpha=float(target_b_over_alpha),
                    phase_steps=phase_steps, normalize_coarse_steps=normalize_coarse_steps,
                    check_gradient_headroom=check_gradient_headroom, zero_coarse_duals=zero_coarse_duals,
                    coarse_log_step_cap=coarse_log_step_cap,
                    relative_coarse_step_cap=relative_coarse_step_cap,
                    acceptance=.9, stall_window_queries=stall_window_queries,
                    stall_nonimproving_windows=2, stall_min_relative_improvement=.01,
                    restart_step_multipliers=restart_step_multipliers))
    job = _Job(directory, task, begin+float(max_seconds), progress_callback)
    try:
        result = run_warm(job, mdp, initial_center=initial_center)
    except (Deadline, FloatingPointError, OverflowError, ValueError,
            RuntimeError, np.linalg.LinAlgError) as exc:
        result = dict(status="deadline_censored" if isinstance(exc, Deadline) else "numerical_failure",
                      stop_reason="exception", checks_passed=False,
                      target_reached=False, certificate=None, snapshots={},
                      training_calls=int(job.training_calls),
                      numerical_stop={"type":type(exc).__name__,"message":str(exc)})
    result.update(elapsed_seconds=time.perf_counter()-begin,
                  cpu_seconds=time.process_time()-cpu_begin,
                  max_seconds=float(max_seconds), steps=dict(steps),
                  phase_steps=phase_steps, normalize_coarse_steps=normalize_coarse_steps,
                  check_gradient_headroom=check_gradient_headroom, zero_coarse_duals=zero_coarse_duals,
                  initial_center_variant="project_default" if initial_center is None else "explicit_input_only",
                  requested_initial_center=None if initial_center is None else np.asarray(initial_center).copy())
    write(directory/"warm_result.json", result)
    return result


def _exclude_q_target(q, checked_q, checked_difference, gamma, tolerance):
    """Use the last Bellman evaluation to screen a fresh Q candidate.

    Monotonicity and discounted translation equivariance put the change in
    each Bellman backup between gamma * min(delta) and gamma * max(delta).
    Widen the resulting residual interval slightly for numerical checks.
    """
    delta = q - checked_q
    shifted = checked_difference - delta
    max_lower = float(np.max(shifted) + gamma * np.min(delta))
    min_upper = float(np.min(shifted) + gamma * np.max(delta))
    padding = 1e-10 * max(1., float(np.max(np.abs(q))), float(np.max(np.abs(checked_q))))
    return max(max_lower, -min_upper) > tolerance + padding


def refine_snapshot(mdp, snapshot_path, method, steps, budget, max_seconds,
                    target, check_every=100, progress_callback=None, *, check_rule="periodic", suffix=1):
    """Refine a carried warm snapshot; ``budget`` covers this stage only.

    The stage charges one certified-domain setup envelope when refinement is
    needed, one envelope per OE update or two per MP update, and every required
    original-Q verification. The initial carried-point check is also charged.
    Suffix averages use updated OE points or MP predictors. Deadline is soft for
    an in-flight envelope and final verification. Warm source calls are returned
    separately so the runner can charge complete fresh pipelines on evaluation.

    Screened mode runs the periodic checks and screens each intervening
    average using the last checked Bellman residual. Every candidate that
    might pass receives a full, charged Bellman check.
    """
    if method not in ("oe", "mp"):
        raise ValueError("method must be oe or mp")
    _budget(budget)
    _positive_seconds(max_seconds)
    if not np.isfinite(target) or target <= 0:
        raise ValueError("target must be finite and positive")
    if (isinstance(check_every, bool) or not isinstance(check_every, (int, np.integer))
            or check_every < 1):
        raise ValueError("check_every must be an integer >= 1")
    if check_rule not in ("periodic", "screened"):
        raise ValueError("check_rule must be periodic or screened")
    if set(steps) != {"eta", "beta"} or not all(np.isfinite(v) and v > 0 for v in steps.values()):
        raise ValueError("steps must have positive finite eta and beta")
    begin, cpu_begin = time.perf_counter(), time.process_time()
    deadline = begin+float(max_seconds)
    snapshot_path = Path(snapshot_path).resolve()
    snap = read(snapshot_path)
    source_calls = int(snap.get("source_calls", 0))
    counts = dict(setup_calls=0, update_calls=0, verification_calls=0)
    history = []
    iterations = 0
    verified_iteration = None
    status, error = "call_limit", None
    certificate = residual = None
    recovered = verified_point = None
    checked_difference = None
    setup_seconds = update_seconds = verification_seconds = 0.
    screening_seconds = 0.
    checks_skipped = 0
    center = np.asarray(snap["center"], dtype=float)
    certificate_center = float(snap["certificate"])
    c = np.asarray(snap.get("c", np.ones(mdp.n_states)), dtype=float)
    if not snap.get("domain_valid") or not snap.get("checks_passed"):
        raise ValueError("Warm snapshot failed its domain/handoff contract")
    domain = Domain(**{k:np.asarray(v) if k in ("q_lower","q_upper") else v
                       for k,v in snap["domain"].items()})
    with np.load(snap["state_file"]) as saved:
        if not np.array_equal(saved["center"],center) or not np.array_equal(saved["c"],c):
            raise ValueError("Carried point has different coordinates/objective weights")
        z = Point(*(saved["point_"+name].copy() for name in ("y","q","mu","lam")))
    average = z.copy()
    per_update = 1 if method == "oe" else 2
    residual_tolerance = target * (1. - mdp.gamma)

    def spent():
        return sum(counts.values())

    def verify(point):
        nonlocal recovered, residual, certificate, verified_iteration, verified_point, verification_seconds
        nonlocal checked_difference
        if spent() >= budget:
            raise RuntimeError("No reserved final verification call")
        start = time.perf_counter()
        try:
            candidate = recover(mdp,center,point)
            counts["verification_calls"] += 1
            _, tq = bellman(mdp,candidate["v"])
            difference = tq - candidate["q"]
            r = float(np.max(np.abs(difference)))
            b = r/(1-mdp.gamma)
            if not np.isfinite(b):
                raise FloatingPointError("Nonfinite common Q residual")
        finally:
            verification_seconds += time.perf_counter()-start
        recovered,residual,certificate = candidate,r,b
        checked_difference = difference
        verified_iteration,verified_point = iterations,point.copy()
        history.append(dict(iteration=iterations,calls=spent(),
                            wall_seconds=time.perf_counter()-begin,
                            certificate=certificate,residual=residual))
        if progress_callback is not None:
            progress_callback({"stage":"refinement",**history[-1]})

    class CountedOracle(SaddleOracle):
        def __init__(self, stage):
            super().__init__(mdp,center,c=c)
            self.stage = stage

        def envelope(self,y):
            if time.perf_counter() >= deadline:
                raise Deadline("refinement wall limit")
            if spent()+1 >= budget:
                raise RuntimeError("Reserved final verification call reached")
            counts[self.stage] += 1
            return super().envelope(y)

    try:
        verify(average)
        if certificate <= target:
            status = "accepted"
        elif time.perf_counter() >= deadline:
            status = "time_limit"
        elif spent()+1+per_update+1 <= budget:
            start = time.perf_counter()
            domain = build_domain(CountedOracle("setup_calls"),certificate_center,
                                  xi=float(snap.get("domain_xi",.15)))
            z = domain.project(z)
            setup_seconds = time.perf_counter()-start
            oracle = CountedOracle("update_calls")
            total,cache = z.scaled(0.),None
            from collections import deque
            retained=deque()
            assert isinstance(suffix,int) and suffix>=1
            while spent()+per_update+1 <= budget:
                if time.perf_counter() >= deadline:
                    status = "time_limit"
                    break
                start = time.perf_counter()
                try:
                    f,_ = oracle(z)
                    if method == "oe":
                        direction = f if cache is None else f.scaled(2).plus(cache,-1)
                        candidate = prox(z,direction,domain,**steps)
                        z,cache,add = candidate,f,candidate
                    else:
                        predictor = prox(z,f,domain,**steps)
                        correction,_ = oracle(predictor)
                        z = prox(z,correction,domain,**steps)
                        add = predictor
                    if not all(np.all(np.isfinite(block)) for p in (z,add) for block in p.blocks()):
                        raise FloatingPointError("Nonfinite refinement point")
                    total = total.plus(add)
                    iterations += 1
                    retained.append(add)
                    nretain=(iterations+suffix-1)//suffix
                    if len(retained)>nretain:
                        total=total.plus(retained.popleft(),-1.)
                    assert len(retained)==nretain
                    average = total.scaled(1/nretain)
                finally:
                    update_seconds += time.perf_counter()-start
                check_due = iterations % check_every == 0 or spent()+per_update+1 > budget
                if check_rule == "screened" and not check_due:
                    check_start = time.perf_counter()
                    q = center[:, None] + mdp.alpha * np.log(average.q)
                    check_due = not _exclude_q_target(
                        q, recovered["q"], checked_difference, mdp.gamma, residual_tolerance,
                    )
                    screening_seconds += time.perf_counter() - check_start
                    checks_skipped += int(not check_due)
                if check_due:
                    verify(average)
                    if certificate <= target:
                        status = "accepted"
                        break
            if verified_iteration != iterations:
                verify(average)
            if certificate <= target:
                status = "accepted"
            elif time.perf_counter() >= deadline:
                status = "time_limit"
            if not domain_contains_relative(domain,average):
                raise FloatingPointError("Average lies outside its certified domain")
    except Deadline:
        status = "time_limit"
        if spent() < budget and verified_iteration != iterations:
            verify(average)
        if certificate is not None and certificate <= target:
            status = "accepted"
    except (FloatingPointError,OverflowError,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
        status,error = "numerical_failure",{"type":type(exc).__name__,"message":str(exc)}
        if spent() < budget and verified_iteration != iterations:
            try:
                verify(average)
            except (FloatingPointError,OverflowError,ValueError,RuntimeError,np.linalg.LinAlgError):
                pass
    total_calls = spent()
    counts.update(total_calls=total_calls,row_solves=total_calls*mdp.n_states*mdp.n_actions,
                  transition_samples=0,incomplete_update_calls=counts["update_calls"]-per_update*iterations)
    elapsed = time.perf_counter()-begin
    return dict(method=method,status=status,solver_status=status,error=error,
                accepted=status=="accepted",target=float(target),
                certificate=certificate,q_certificate=certificate,q_error_certificate=certificate,
                residual_certificate=certificate,q_residual=residual,q_bellman_residual=residual,
                v=None if recovered is None else recovered["v"],
                q=None if recovered is None else recovered["q"],
                policy=None if recovered is None else recovered["policy"],
                center=center.copy(),final_lifted_point=None if verified_point is None else {
                    name:block.copy() for name,block in zip(("y","q","mu","lam"),verified_point.blocks())},
                iterations=iterations,verified_iteration=verified_iteration,history=history,
                calls=total_calls,counters=counts,source_warm_calls=source_calls,
                pipeline_calls=source_calls+total_calls,
                max_calls=int(budget),max_seconds=float(max_seconds),steps=dict(steps),
                elapsed_seconds=elapsed,wall_seconds=elapsed,cpu_seconds=time.process_time()-cpu_begin,
                setup_seconds=setup_seconds,optimization_seconds=update_seconds,
                verification_seconds=verification_seconds,check_every=int(check_every),
                check_rule=check_rule,screening_seconds=screening_seconds,
                checks_skipped_by_screen=checks_skipped,
                source_snapshot=str(snapshot_path),initialization_variant="carry_all; OE memory reset",
                suffix_denominator=suffix, output_definition=("lifted suffix average of updated OE points" if method=="oe"
                                   else "lifted suffix average of MP predictors") if verified_iteration else
                                  "carried warm point (zero verified refinement updates)")
