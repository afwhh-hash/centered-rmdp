"""Fixed total work, including all preparation and restart work."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import time
from recentering.run import Study
from .common import CONFIG, read, save, warm_records


def run(out, workers, calibrate, smoke):
    design = read(CONFIG/'recentering.json')
    if smoke:
        design['cells'] = design['cells'][:1]
        design['cells'][0].update(evaluation_seeds=[7210], total_budget=4000, warm_cap=2000)
        design['counts'] = dict(primary_evaluation_parameter_cases=1,
                                primary_evaluation_trajectories_before_deduplication=6)
    save(out/'frozen_design.json', design)
    save(out/'anchors.json', read(CONFIG/'anchors.json'))
    save(out/'manifest.json', dict(cells=design['cells'], start_epoch=time.time()))
    run = Study(SimpleNamespace(output=out, workers=workers))
    run.block = 'paper'
    with run.lock, ProcessPoolExecutor(max_workers=workers) as run.pool:
        if calibrate:
            run.original_sources('development')
            run.warm_calibration()
            run.refinement_calibration()
        else:
            cfg = read(CONFIG/'recentering_steps.json')
            run.warm_choices = {k:dict(steps=v) for k,v in cfg['warm'].items()}
            run.choices = {k:{level:{m:dict(steps=p) for m,p in methods.items()}
                              for level,methods in levels.items()} for k,levels in cfg['refinement'].items()}
        run.evaluation()
        results = [r for r in run.records.values() if r['suite']=='evaluation']
        assert len(results) == (6 if smoke else 378)
        warm_records(sorted(results, key=lambda x:x['job_id']), out)
        run.status('completed')
