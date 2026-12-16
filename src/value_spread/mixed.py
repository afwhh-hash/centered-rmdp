"""Run the policy-preserving value-spread comparison with mixed successor regimes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import hashlib
from pathlib import Path

# The shared runner sets one numerical thread per worker before importing NumPy.
from .run import persist_design, put_status, ref_trial, timed_conic, warm_trial

import numpy as np
from rmdp.core import value_iteration
from rmdp.environments import TabularMDP
from rmdp.kl import solve_kl_rows
from recentering.common import model_hashes, read, write
from . import design
from .report import check_warm, q_residual, require
from .rvi import warm_rvi, refine_rvi, audit_endpoint
RETRY_WARM_CALLS = 1000


ORIGINAL = Path(__file__).resolve().parents[2] / "configs" / "spread_base"
SEEDS = tuple(range(7310, 7340))
ARMS = ("midpoint", "global_offset", "row_local", "oe", "mp")


def mixed_base(seed):
    """Keep the original base rewards and action assignments. Mix both successor regimes."""
    _, reward, groups, favored = design.family(seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    transition = np.zeros((design.STATES, design.ACTIONS, design.STATES))
    per_regime = design.BRANCHING // 2
    for group in (0, 1):
        eligible = np.flatnonzero(groups == group)
        for s, a in np.ndindex(reward.shape):
            support = rng.choice(eligible, per_regime, replace=False)
            weight = 0.8 if favored[s, a] == group else 0.2
            transition[s, a, support] = weight * rng.dirichlet(np.full(per_regime, 2.0))
        require(np.all(np.count_nonzero(transition[:, :, eligible], axis=2) == per_regime),
                "five distinct successors per regime")
        require(np.allclose(transition[:, :, eligible].sum(axis=2),
                            np.where(favored == group, 0.8, 0.2), rtol=0, atol=1e-14),
                "prescribed nominal regime masses")
    require(np.all(favored.sum(axis=1) == 2), "two high-mass actions per state")
    return TabularMDP(transition, reward, design.GAMMA, design.ALPHA, design.RADIUS), groups


def prepare_base(out, seed):
    path = out / "base" / f"seed-{seed}.npz"
    if path.exists():
        return
    base, groups = mixed_base(seed)
    reference = value_iteration(base, tolerance=1e-11)
    require(reference["certificate"] <= 1e-11, f"base reference for {seed}")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, transition=base.transition, base_reward=base.reward, groups=groups,
                        v=reference["v"], q=reference["q"], policy=reference["policy"])
    tmp.replace(path)


def shifted_instance(base, ratio):
    """Use the base solution only for constructing rewards and scoring returned solutions."""
    h = (base["groups"] - 0.5) * (ratio * design.ALPHA)
    v_star = base["v"] + h
    q_star = base["q"] + h[:, None]
    reward = base["base_reward"]
    if ratio:
        p = base["transition"].reshape(-1, design.STATES)
        m = solve_kl_rows(p, v_star, design.RADIUS).value.reshape(reward.shape)
        reward = q_star - design.GAMMA * m
    mdp = TabularMDP(base["transition"], reward, design.GAMMA, design.ALPHA, design.RADIUS)
    return mdp, v_star, q_star


def eligible(attempt):
    return attempt["valid"] and attempt["endpoint"] <= .125


def phase_one(mdp, cfg, directory, seed, ratio, choice):
    task = dict(choice["warm"], gap=ratio, seed=seed, calls=cfg["warm_calls"],
                seconds=cfg["warm_seconds"], directory=directory / "phase_one")
    warm = warm_trial(task, mdp=mdp)
    attempts = [warm]
    if not eligible(warm):
        retry = dict(choice["warm"], gap=ratio, seed=seed, candidate="larger_coarse_cap",
                     relative_coarse_step_cap=1.6,
                     calls=min(cfg["warm_calls"], cfg["warm_calls"] + RETRY_WARM_CALLS - warm["calls"]),
                     seconds=min(cfg["warm_seconds"], cfg["total_seconds"] - warm["elapsed_seconds"]),
                     directory=directory / "phase_one_retry")
        if retry["calls"] >= 3 and retry["seconds"] > 0:
            attempts.append(warm_trial(retry, mdp=mdp))
    for attempt in attempts:
        log = read(attempt["warm_result"])
        require(attempt["prefix_calls"] == 0 and attempt["prefix_backups"] == 0
                and np.array_equal(log["requested_initial_center"], design.initial_center(mdp)),
                "scalar midpoint without Bellman initialization")
    return attempts


def run_case(out, cfg, seed, ratio):
    directory = out / "cases" / f"d{ratio:02d}-s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "case.json"
    if record.exists():
        return read(record)
    with np.load(out / "base" / f"seed-{seed}.npz") as base:
        mdp, v_star, q_star = shifted_instance(base, ratio)
        # A separate RVI solve, initialized at zero on the actual shifted model.
        check = value_iteration(mdp, tolerance=1e-10)
        policy_difference = float(np.max(np.abs(check["policy"] - base["policy"])))
    ref_bound = q_residual(mdp, q_star)
    q_difference = float(np.max(np.abs(check["q"] - q_star)))
    v_difference = float(np.max(np.abs(check["v"] - v_star)))
    require(ref_bound < 2e-10 and max(q_difference, v_difference, policy_difference) < 3e-10,
            f"shifted RVI and optimal-policy verification for {seed}, d/alpha={ratio}")

    choice = cfg["frozen_steps"][str(ratio)]
    if cfg.get("replay"):
        import zipfile
        import json
        with zipfile.ZipFile(Path(__file__).resolve().parents[2]/"results/spread_handoffs.zip") as bank:
            state = directory/"handoff.npz"
            state.write_bytes(bank.read(directory.name+".npz"))
            snap = json.loads(bank.read(directory.name+".json"))
        snap["state_file"] = str(state)
        info = state.with_suffix(".json")
        write(info, snap)
        calls, seconds = snap["calls"], snap["seconds"]
        warm = dict(valid=True, hit=snap["certificate"]<=.1*mdp.alpha,
                    snapshot=str(info), center=snap["center"], certificate=snap["certificate"],
                    warm_result=str(info), adaptive_calls=calls)
        handoff = True
        n_attempts = snap["attempts"]
    else:
        attempts = phase_one(mdp, cfg, directory, seed, ratio, choice)
        warm = min(attempts, key=lambda a: a["endpoint"] if a["valid"] else float("inf"))
        handoff = eligible(warm)
        if handoff and not warm["hit"]:
            accepted = sorted(Path(warm["snapshot"]).parent.glob("accepted_*.json"))
            if accepted:
                warm = dict(warm, snapshot=str(accepted[-1]))
        calls = sum(attempt["calls"] for attempt in attempts)
        seconds = sum(attempt["elapsed_seconds"] for attempt in attempts)
        n_attempts = len(attempts)
    remaining = cfg["total_seconds"] - seconds
    remaining_calls = cfg["total_calls"] - calls
    arrays = dict(reward=mdp.reward, reference_q=q_star)
    row = dict(seed=seed, d_over_alpha=ratio, transition_sha256=model_hashes(mdp)["transition"],
               reference_q_bound=ref_bound, rvi_q_difference=q_difference,
               rvi_v_difference=v_difference, rvi_policy_difference=policy_difference,
               phase_one_hit=warm["hit"], phase_one_handoff=handoff, phase_one_calls=calls, phase_one_seconds=seconds,
               phase_one_attempts=n_attempts, phase_one_certificate=warm["certificate"])

    if handoff:
        require(warm["certificate"] <= .125 * mdp.alpha, "handoff bound")
        check_warm(mdp, warm, v_star, f"{ratio}/{seed}")
        arrays["center"] = np.asarray(warm["center"])
    _, own, warm_count, _ = warm_rvi(mdp, .1 * mdp.alpha, cfg["total_calls"])
    _, own_count, _, _ = refine_rvi(mdp, own, cfg["target"], cfg["total_calls"] - warm_count)
    row.update(rvi_warm=warm_count, rvi_refine=own_count, rvi_from_oe=None, rvi_cert=None)
    if handoff:
        snap = read(Path(warm["snapshot"]))
        with np.load(snap["state_file"]) as state:
            initial = state["center"][:, None] + mdp.alpha*np.log(state["point_q"])
        q, count, bound, _ = refine_rvi(mdp, initial, cfg["target"], remaining_calls)
        audit_endpoint(mdp, q, bound, q_star, ref_bound, cfg["target"])
        row.update(rvi_from_oe=count, rvi_cert=bound)
    for arm in ARMS:
        result = {}
        status = "phase_one_missed" if not handoff else "budget_exhausted"
        uses_center = arm != "midpoint"
        if arm in design.METHODS:
            if handoff and remaining_calls >= 3 and remaining > 0:
                task = dict(directory=directory / arm, candidate="frozen", gap=ratio, seed=seed,
                            method=arm, steps=choice["refiners"][arm], warm=warm,
                            calls=remaining_calls, seconds=remaining, check_rule=cfg["check_rule"],
                            require_warm_target=False, first_calls=cfg["ref_first_calls"],
                            fallback_steps=choice["refiner_fallbacks"][arm])
                trial = ref_trial(task, mdp=mdp)
                result = trial["result"]
                require(trial["source_warm"] == warm["warm_result"], "shared Phase I handoff")
        elif not uses_center or (handoff and remaining > 0 and remaining_calls >= 2):
            cap = min(cfg["conic_seconds"], remaining) if uses_center else cfg["conic_seconds"]
            path = directory / f"{arm}.json"
            if path.exists():
                result = read(path)
            else:
                result = timed_conic(mdp, cap, cfg["conic_tolerance"],
                                     warm["center"] if uses_center else None,
                                     warm["certificate"] if uses_center else None,
                                     row_local_offsets=(arm == "row_local"))
                write(path, result)
            if uses_center and "conic_model" in result:
                require(np.array_equal(result["center"], arrays["center"])
                        and result["center_certificate"] == warm["certificate"],
                        "same Phase I center and certificate for Clarabel")
                require(result["conic_model"]["offset_rule"] ==
                        ("global_mean" if arm == "global_offset" else "nominal_successor_mean"),
                        "Clarabel offset selection")

        used = result.get("calls", result.get("diagnostic_bellman_calls", 0))
        elapsed = result.get("elapsed_seconds", 0.)
        budget_ok = bool(result) and (not uses_center or
                     (used <= remaining_calls and elapsed <= remaining))
        if arm not in design.METHODS:
            budget_ok = budget_ok and elapsed <= cfg["conic_seconds"]
        err = None
        bound = result.get("q_certificate")
        if result.get("q") is not None:
            q = np.asarray(result["q"])
            require(q.shape == q_star.shape and np.isfinite(q).all(), "finite returned Q")
            err = float(np.max(np.abs(q - q_star)))
            require(np.isclose(bound, q_residual(mdp, q), atol=1e-9, rtol=2e-8)
                    and err <= bound + ref_bound + 2e-10, "independent returned-Q check")
            arrays[f"{arm}_q"] = q
        row.update({f"{arm}_status": result.get("solver_status", result.get("status", status)),
                    f"{arm}_e_Q": err, f"{arm}_q_bound": bound, f"{arm}_calls": used,
                    f"{arm}_seconds": elapsed, f"{arm}_budget_ok": budget_ok,
                    f"{arm}_target_hit": budget_ok and err is not None and err <= cfg["target"]})
        if arm in design.METHODS:
            row[f"{arm}_certified"] = bool(budget_ok and result.get("accepted")
                                           and bound is not None and bound <= cfg["target"])
    np.savez_compressed(directory / "solutions.npz", **arrays)
    write(record, row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=Path, default=ORIGINAL.parent / "value_spread.json")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    seeds = SEEDS[:1] if args.smoke else SEEDS
    gaps = [8] if args.smoke else design.GAPS
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.out.resolve()
    (out / "base").mkdir(parents=True, exist_ok=True)
    cfg = dict(replay=args.replay, seeds=seeds, gaps=gaps, arms=ARMS, states=design.STATES, actions=design.ACTIONS,
               branching=design.BRANCHING, gamma=design.GAMMA, alpha=design.ALPHA, radius=design.RADIUS,
               successors_per_regime=5, high_regime_masses=[0.2, 0.8], actions_per_mass=2,
               within_regime_dirichlet=2.0, reference_rvi_tolerance=1e-11,
               initializer="midpoint", target=design.TARGET, warm_target_ratio=design.WARM_TARGET,
               warm_calls=4200, warm_seconds=120., total_calls=8000, total_seconds=180.,
               conic_seconds=45., conic_tolerance=1e-8, check_rule="screened",
               check_every=design.CHECK_EVERY, ref_first_calls=1500, retry_calls=RETRY_WARM_CALLS,
               retry_coarse_log_cap=1.6, frozen_steps=read(args.steps),
               frozen_sha256=hashlib.sha256(args.steps.read_bytes()).hexdigest())
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        persist_design(out, cfg)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(prepare_base, out, seed) for seed in seeds]):
                future.result()
            print("Mixed base models and RVI references ready", flush=True)
            # Interleave shifts across workers so progress includes the whole range.
            cases = [(seed, gaps[(i+j) % len(gaps)])
                     for j in range(len(gaps)) for i, seed in enumerate(seeds)]
            jobs = [pool.submit(run_case, out, cfg, seed, ratio) for seed, ratio in cases]
            rows = []
            put_status(out, "evaluation", 0, len(jobs))
            for future in as_completed(jobs):
                row = future.result()
                rows.append(row)
                put_status(out, "evaluation", len(rows), len(jobs))
                print(f"{len(rows)}/{len(jobs)} seed={row['seed']} d/alpha={row['d_over_alpha']} "
                      f"Phase I={row['phase_one_hit']} OE={row['oe_certified']} MP={row['mp_certified']}",
                      flush=True)
        rows.sort(key=lambda row: (row["d_over_alpha"], row["seed"]))
        require(len(rows) == len(set(cases)) == len({(r["seed"], r["d_over_alpha"]) for r in rows}),
                "complete paired experiment")
        tmp = out / "mixed_successor_cases.tmp"
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(out / "mixed_successor_cases.csv")
        put_status(out, "complete", len(rows), len(rows))


if __name__ == "__main__":
    main()
