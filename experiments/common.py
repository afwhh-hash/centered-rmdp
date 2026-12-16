"""Small, portable data interfaces shared by evaluation and rendering."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs'
RESULTS = ROOT / 'results'


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write(path, records):
    records = list(records)
    if not records:
        raise ValueError(f'No observations for {path.name}')
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        writer.writeheader()
        writer.writerows(records)


def warm_records(records, out):
    endpoints, history = [], []
    for z in records:
        if not z['checks_passed'] or z['status'] != 'completed':
            raise RuntimeError(z.get('error', z['job_id']))
        c = z['cell']
        row = dict(job_id=z['job_id'], family=c['family'], method=z['method'], level=z['level'],
                   gamma=c['gamma'], alpha=c['alpha'], seed=z['seed'], target_attained=z['requested_target_hit'],
                   total_work=z['pipeline_calls'])
        for name, point in [('initial', 'initial'), ('final', 'average')]:
            for key, metric in [('q', 'q_error'), ('policy', 'policy_loss')]:
                row[name+'_'+key] = z['measured'][point][metric]
        endpoints.append(row)
        history.extend(dict(job_id=z['job_id'], work=p['pipeline_calls'], error=p['q_error']) for p in z['history'])
    write(out/'refinement_points.csv', endpoints)
    write(out/'workload.csv', history)


def sampled_records(records, out):
    data = []
    for b, r in records:
        t = r['task']
        if r['status'] != 'completed':
            raise RuntimeError(r.get('traceback', t['id']))
        for point in r['checkpoints']:
            data.append(dict(branching=b, method=t['method'], model=t['model_seed'], stream=t['data_seed'],
                             budget=point['checkpoint'], q_error=point['q_error'], policy_loss=point['policy_loss'],
                             initial_q=r['initial_metrics']['q_error'], initial_policy=r['initial_metrics']['policy_loss'],
                             prefix=point['sample_prefix_hash']))
    write(out/'sampled_garnet.csv', data)
