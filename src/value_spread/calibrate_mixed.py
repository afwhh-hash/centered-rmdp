"""Calibrate a shared Phase I schedule on mixed models before paired evaluation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import itertools
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .mixed import ORIGINAL, SEEDS, prepare_base, shifted_instance
from .run import persist_design, put_status, warm_trial

import numpy as np
from recentering.common import clean, read, write
from . import design
from .report import require


SCREEN = (7400, 7401, 7402)
FINE = (7410, 7411, 7412)
CONFIRM = tuple(range(7420, 7428))
SCREEN_GAPS = (24, 32)
FINE_GAPS = (0, 8, 24, 32)
SCREEN_BUDGET = 700
FINE_BUDGET = 1600
CONFIRM_BUDGET = 4200
LATER = (
    ((.099148, 3.2), (.00019365, 204.8)),
    ((.024787, 6.4), (.0003873, 102.4)),
    ((.05, 3.2), (.00155, 25.6)),
    ((.025, 3.2), (.0062, 6.4)),
    ((.05, 6.4), (.0124, 3.2)),
)


def pair(values):
    return dict(zip(("eta", "beta"), values))


def coarse_grid():
    # First reproduce a range of the original envelope-scaled schedules.
    normalized = ((.05,25.6), (.025,51.2), (.0125,51.2), (.0125,3.2),
                  (.05,1.6), (.2,.4), (.1,6.4), (.00625,.8))
    proposals = [(p, True, None, 200) for p in normalized]
    # A finite cap uses only the available primal OE direction; no new query is needed.
    for p, cap in itertools.product(((.025,1.6), (.1,6.4), (.05,25.6), (.25,1.6)),
                                    (.25, .75, 1.5)):
        proposals.append((p, False, cap, 80))
    for p, cap in itertools.product(((.05,25.6), (.2,1.6)), (.5, 1.5)):
        proposals.append((p, True, cap, 80))
    return {f"c{i:02d}": dict(coarse=pair(p), normalize=norm, cap=cap, window=width)
            for i, (p, norm, cap, width) in enumerate(proposals)}


def schedule(candidate, coarse, later, original):
    # Retain the same acceptance, reset and valid-box rules throughout the grid.
    warm = dict(original["0"]["warm"], candidate=candidate, steps=coarse["coarse"],
                phase_steps=[coarse["coarse"], *map(pair, later)],
                normalize_coarse_steps=coarse["normalize"], coarse_log_step_cap=coarse["cap"],
                stall_window_queries=coarse["window"])
    return warm


def trial(root, stage, candidate, warm, seed, gap, target, budget):
    record = root / stage / candidate / f"d{gap:02d}-s{seed}.json"
    if record.exists():
        return read(record)
    with np.load(root / "base" / f"seed-{seed}.npz") as base:
        mdp, _, _ = shifted_instance(base, gap)
    with TemporaryDirectory(dir=root / "tmp") as name:
        task = dict(warm, candidate=candidate, gap=gap, seed=seed, calls=budget,
                    seconds=120., target_b_over_alpha=target, directory=Path(name))
        row = warm_trial(task, mdp=mdp)
        details = read(row["warm_result"])
        require(row["prefix_calls"] == 0 and row["start"] == "midpoint", "midpoint calibration")
        observed = dict(candidate=candidate, gap=gap, seed=seed, calls=row["calls"],
                        seconds=row["elapsed_seconds"], hit=row["hit"], end_ratio=row["endpoint"],
                        target_ratio=target, status=row["status"], reason=row["stop_reason"],
                        coarse_updates=details.get("coarse_updates"),
                        clipped_updates=details.get("clipped_coarse_updates"),
                        restarts=len(details.get("restarts", [])),
                        centers=[(r["source_calls"], r["new_certificate"]/mdp.alpha)
                                 for r in details.get("recenterings", [])])
    write(record, observed)
    return observed


def metrics(rows):
    missing = [r for r in rows if not r["hit"]]
    work = [r["calls"] for r in rows]
    # The worst terminal ratio distinguishes schedules when budget-censored.
    worst_miss = max((r["end_ratio"] if r["end_ratio"] is not None else 1e300
                      for r in missing), default=0.)
    return dict(trials=len(rows), hits=len(rows)-len(missing), worst_miss_ratio=worst_miss,
                p90_calls=float(np.quantile(work, .9)), median_calls=median(work), max_calls=max(work),
                total_calls=sum(work))


def ranking_key(item):
    candidate, m = item
    return (-m["hits"], m["worst_miss_ratio"], m["p90_calls"], m["median_calls"], m["max_calls"],
            candidate)


def race(pool, root, name, schedules, seeds, gaps, target, budget):
    jobs = [pool.submit(trial, root, name, candidate,
                       warm["by_gap"][str(gap)] if "by_gap" in warm else warm,
                       seed, gap, target, budget)
            for candidate, warm in schedules.items() for gap in gaps for seed in seeds]
    groups = {c: [] for c in schedules}
    print(f"{name}: {len(schedules)} schedules, {len(jobs)} trials", flush=True)
    put_status(root, name, 0, len(jobs))
    for i, f in enumerate(as_completed(jobs), start=1):
        row = f.result()
        groups[row["candidate"]].append(row)
        if i % 12 == 0 or i == len(jobs):
            put_status(root, name, i, len(jobs))
    scores = {c: metrics(rows) for c, rows in groups.items()}
    ranking = [c for c, _ in sorted(scores.items(), key=ranking_key)]
    write(root / f"{name}_ranking.json", dict(ranking=ranking, scores=scores, schedules=schedules))
    print(f"{name}: best {[(c, scores[c]['hits'], scores[c]['p90_calls']) for c in ranking[:4]]}",
          flush=True)
    return ranking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.out.resolve()
    for folder in ("base", "tmp"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    seeds = SCREEN + FINE + CONFIRM
    require(len(set(seeds)) == len(seeds) and set(seeds).isdisjoint(SEEDS), "separate seed splits")
    original_path = ORIGINAL / "frozen_steps.json"
    original = read(original_path)
    grid = coarse_grid()
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        persist_design(root, dict(screen_seeds=SCREEN, screen_gaps=SCREEN_GAPS,
            fine_seeds=FINE, fine_gaps=FINE_GAPS, confirm_seeds=CONFIRM, confirm_gaps=design.GAPS,
            evaluation_seeds=SEEDS, coarse_grid=grid, later_grid=LATER, budgets=(
            SCREEN_BUDGET, FINE_BUDGET, CONFIRM_BUDGET), target_ratios=(1., .1, .1),
            coarse_finalists=3, full_finalists=3, ranking="max hits, then min worst missed residual ratio, "
            "90th percentile calls, median calls, maximum calls, candidate id",
            original_frozen_sha256=hashlib.sha256(original_path.read_bytes()).hexdigest()))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(prepare_base, root, seed) for seed in seeds]):
                f.result()
            coarse = {c: schedule(c, v, LATER[0], original) for c, v in grid.items()}
            ranked = race(pool, root, "coarse", coarse, SCREEN, SCREEN_GAPS, 1., SCREEN_BUDGET)
            full = {}
            for c, j in itertools.product(ranked[:3], range(len(LATER))):
                name = f"{c}-f{j}"
                full[name] = schedule(name, grid[c], LATER[j], original)
            ranked = race(pool, root, "fine", full, FINE, FINE_GAPS, .1, FINE_BUDGET)
            finalists = {c: full[c] for c in ranked[:3]}
            # Compare transferred per-gap settings on the same confirmation cases.
            controls = dict(finalists, transfer=dict(by_gap={g: v["warm"] for g, v in original.items()}))
            ranked = race(pool, root, "confirm", controls, CONFIRM, design.GAPS, .1, CONFIRM_BUDGET)
        winner = next(c for c in ranked if c in finalists)
        # Phase II and the historical reserve attempt remain exactly as originally frozen.
        options = {}
        for g in design.GAPS:
            key = str(g)
            old_warm = original[key]["warm"]
            options[key] = dict(original[key], warm=finalists[winner], retry_template=old_warm)
            require(options[key]["refiners"] == original[key]["refiners"]
                    and options[key]["refiner_fallbacks"] == original[key]["refiner_fallbacks"],
                    "original refinement steps")
        write(root / "frozen_steps.json", options)
        put_status(root, "frozen", len(finalists), len(finalists), winner=winner,
                   frozen_sha256=hashlib.sha256((root / "frozen_steps.json").read_bytes()).hexdigest())
        print("Frozen", winner, clean(finalists[winner]["phase_steps"]), flush=True)


if __name__ == "__main__":
    main()
