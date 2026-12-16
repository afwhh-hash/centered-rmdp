"""Constrained 32-state model. The same pilot initializes every learner."""
from concurrent.futures import ProcessPoolExecutor
from .common import CONFIG, read, save, write
from policy_constraints.sampled_maintenance import garnet_budget as study
from policy_constraints.sampled_maintenance.large_scale import prepare_start
from policy_constraints.sampled_maintenance.run import setup_audit


def run(out, workers, calibrate, smoke):
    save(out/'reference.json', setup_audit())
    prepare_start(out)
    if calibrate:
        study.run(out, out, workers)
        return
    arms = list(read(CONFIG/'maintenance.json').items())
    if smoke:
        study.SEEDS['test'] = study.SEEDS['test'][:1]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tests = study.run_stage(pool, 'test', arms, out, out)
    runs = [r for s in tests for r in s['runs']]
    if any(r['max_crew_excess'] > 1e-10 for r in runs):
        raise RuntimeError('Crew limit violated')
    write(out/'measurements.csv', (dict(seed=s['seed'], method=r['method'], **z)
          for s in tests for r in s['runs'] for z in r['records']))
