#!/usr/bin/env python3
"""Replay the numerical exhibits or rerun the experiments in a new directory."""
import argparse
from datetime import datetime
import importlib
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
STUDIES = ('recentering','value_spread','timing','sampled_garnet','maintenance')


def environment():
    # Keep path lookup independent of the working directory and other checkouts.
    source = str(ROOT/'src')
    sys.path[:0] = [source,str(ROOT)]
    os.environ['PYTHONPATH'] = os.pathsep.join([source,str(ROOT)])
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[key]='1'
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/mpl'))
    os.environ.setdefault('XDG_CACHE_HOME', str(ROOT/'.cache'))
    os.environ['MPLBACKEND']='Agg'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--results-only',action='store_true',help='render archived measurements without running solvers')
    modes.add_argument('--experiment', choices=(*STUDIES,'all'),help='run fresh evaluation and render its results')
    modes.add_argument('--smoke',action='store_true',help='exercise all five pipelines on reduced case sets')
    modes.add_argument('--replay-spread',action='store_true',help='rerun refinements and conic solves at the saved OE handoffs')
    parser.add_argument('--calibrate',action='store_true',help='rerun development selection before evaluation')
    parser.add_argument('--workers',type=int,default=6,help='parallel jobs, one numerical thread per process')
    parser.add_argument('--out',type=Path,help='new output directory (default runs/<timestamp>)')
    args=parser.parse_args()
    if args.workers < 1:
        parser.error('Use at least one worker')
    if args.calibrate and not args.experiment:
        parser.error('Use --calibrate with --experiment')
    if not __debug__:
        parser.error('Run without -O to keep numerical checks enabled')
    environment()
    out=(args.out or ROOT/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve()
    if out.exists():
        parser.error('Choose an unused output path')
    out.mkdir(parents=True)
    print(f'Writing results to {out}', flush=True)
    start=time.monotonic()
    if args.results_only:
        from figures.report import render
        render(out)
    else:
        chosen = STUDIES if args.smoke or args.experiment=='all' else (
            'value_spread' if args.replay_spread else args.experiment,)
        paths={}
        for name in chosen:
            print(f'Running {name}',flush=True)
            folder=out/name
            folder.mkdir()
            driver=importlib.import_module('experiments.'+name)
            options={'replay':True} if args.replay_spread else {}
            driver.run(folder,args.workers,args.calibrate,args.smoke,**options)
            paths[name]=folder
        if not args.smoke:
            from figures.report import render
            render(out,paths)
    print(f'Completed in {time.monotonic()-start:.1f} seconds. Results in {out}')


if __name__=='__main__':
    main()
