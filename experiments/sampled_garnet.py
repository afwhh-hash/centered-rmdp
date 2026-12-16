"""Structured Garnets with paired transition prefixes and independent development data."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from sampled.sampled_s30.run import task, ranking
from sampled.temperature_floor.model import prepare
from sampled.temperature_floor.run import trial
from .common import CONFIG, read, save, sampled_records


@lru_cache(maxsize=10)
def population(b, model):
    return prepare(read(CONFIG/f'sampled_b{b}.json')['case'], model)


def evaluate(inputs):
    out, b, job = inputs
    return trial(out, population(b, job['model_seed']), job)


def tune(pool, out, cfg):
    b = cfg['case']['branching']
    candidates = {m:list(range(len(v))) for m,v in cfg['candidates'].items()}
    for split, keep in [('screen', 2), ('confirmation', 1)]:
        models = cfg['development_model_seeds']
        streams = cfg[split+'_sampling_seeds']
        jobs = [(out,b,task(cfg,split,m,i,x,y)) for m,ix in candidates.items()
                for i,x,y in product(ix, models, streams)]
        results = list(pool.map(evaluate, jobs))
        ranks = {m:ranking([r for r in results if r['task']['method']==m], m, ix,
                           len(models)*len(streams)) for m,ix in candidates.items()}
        save(out/(split+'.json'), ranks)
        candidates = {m:[v['candidate'] for v in group if not v['failures']][:keep]
                      for m,group in ranks.items()}
        if any(len(ix)!=keep for ix in candidates.values()):
            raise RuntimeError(f'Incomplete development phase {split}')
    return {m:ix[0] for m,ix in candidates.items()}


def run(out, workers, calibrate, smoke):
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for b in ([6] if smoke else [3,6,15]):
            path = out/f'b{b}'
            path.mkdir()
            cfg = read(CONFIG/f'sampled_b{b}.json')
            selected = tune(pool, path, cfg) if calibrate else cfg['selected']
            save(path/'selected.json', selected)
            models, streams = cfg['evaluation_model_seeds'], cfg['evaluation_sampling_seeds']
            if smoke:
                models, streams = models[:1], streams[:1]
            jobs = [(path,b,task(cfg,'evaluation',m,i,x,y)) for x,y in product(models,streams)
                    for m,i in selected.items()]
            records.extend((b,r) for r in pool.map(evaluate, jobs))
    sampled_records(records, out)
