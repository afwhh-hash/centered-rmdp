"""Compare center-scaled diagonal OE steps with the calibrated scalar schedule."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
from pathlib import Path

from . import design
from .calibrate_mixed import FINE, SCREEN, CONFIRM, pair, race
from .mixed import SEEDS, prepare_base
from .report import require
from .run import persist_design, put_status
from recentering.common import read, write


SCREEN_SEEDS = tuple(range(7430, 7434))
FINAL_SEEDS = tuple(range(7440, 7448))
COARSE = ((.02,25.6,.5),(.01,51.2,.5),(.005,102.4,.5),(.04,12.8,.5),
          (.02,25.6,.25),(.01,51.2,.25),(.02,25.6,.8),(.01,25.6,.5),
          (.02,12.8,.5),(.01,12.8,.35),(.04,25.6,.35),(.01,51.2,.8),
          (.05,12.8,.25),(.03,30.,.4),(.02,51.2,.15),(.005,25.6,.25))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scalar-steps", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.out.resolve()
    for folder in ("base", "tmp"):
        (root/folder).mkdir(parents=True, exist_ok=True)
    seeds = SCREEN_SEEDS + FINAL_SEEDS
    require(len(set(seeds)) == len(seeds) and
            set(seeds).isdisjoint(SCREEN+FINE+CONFIRM+tuple(SEEDS)+(7403,7404)), "fresh development splits")
    scalar = read(args.scalar_steps)
    primary = scalar["0"]["warm"]
    require(all(v["warm"] == primary for v in scalar.values()), "shared scalar incumbent")
    proposals = {}
    for i, (eta,beta,cap) in enumerate(COARSE):
        name = f"diagonal-{i:02d}"
        coarse = pair((eta,beta))
        proposals[name] = dict(primary, candidate=name, steps=coarse,
            phase_steps=[coarse,*primary["phase_steps"][1:]], normalize_coarse_steps=False,
            coarse_log_step_cap=None, relative_coarse_step_cap=cap, stall_window_queries=130)
        require(not proposals[name].get("zero_coarse_duals"), "ordinary dual reset for every proposal")
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        persist_design(root, dict(screen_seeds=SCREEN_SEEDS, confirm_seeds=FINAL_SEEDS,
            screen_gaps=(24,32), confirm_gaps=design.GAPS, coarse_grid=COARSE,
            screen_target_ratio=1., screen_calls=1100, confirm_target_ratio=.1, confirm_calls=4200,
            finalists=3, evaluation_seeds=SEEDS, ranking="same lexicographic criteria as scalar calibration",
            scalar_frozen_sha256=hashlib.sha256(args.scalar_steps.read_bytes()).hexdigest()))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for task in as_completed([pool.submit(prepare_base,root,s) for s in seeds]):
                task.result()
            ranked = race(pool,root,"coarse",proposals,SCREEN_SEEDS,(24,32),1.,1100)
            finalists = {name:proposals[name] for name in ranked[:3]}
            finalists["scalar"] = primary
            ranked = race(pool,root,"confirm",finalists,FINAL_SEEDS,design.GAPS,.1,4200)
        winner = ranked[0]
        frozen = {g:dict(v, warm=finalists[winner]) for g,v in scalar.items()}
        write(root/"frozen_steps.json",frozen)
        put_status(root,"frozen",len(finalists),len(finalists),winner=winner,
                   frozen_sha256=hashlib.sha256((root/"frozen_steps.json").read_bytes()).hexdigest())
        print("Frozen",winner,flush=True)


if __name__ == "__main__":
    main()
