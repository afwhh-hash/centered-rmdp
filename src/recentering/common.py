"""Frozen model grid, atomic records, and single-thread numerical jobs."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
from pathlib import Path
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np


class Deadline(Exception):
    pass


def utc(epoch=None):
    return datetime.fromtimestamp(time.time() if epoch is None else epoch,
                                  timezone.utc).isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True).encode()).hexdigest()


def cells(design):
    return [dict(cell) for cell in design['cells']]


def levels_for_cell(design, cell):
    return cell.get('handoff_levels', design.get('handoff_levels', ['original', 'early', 'target_seeking']))


def seeds(design, cell, split):
    return cell.get(split + '_seeds', design['garnet'][split + '_seeds'])


def make_model(cell, seed):
    try:
        from .models import make_model as make
    except ImportError:
        from models import make_model as make
    return make(cell, seed)


def model_hashes(model):
    return {k: hashlib.sha256(np.ascontiguousarray(getattr(model, k)).tobytes()).hexdigest()
            for k in ('transition', 'reward', 'radius', 'prior')}


class Job:
    def __init__(self, task):
        self.task = task
        self.directory = Path(task['output']) / 'jobs' / task['job_id']
        self.directory.mkdir(parents=True, exist_ok=True)
        self.begin = time.monotonic()
        self.cpu_begin = time.process_time()
        self.training_calls = self.report_calls = self.diagnostic_calls = 0
        self.last_progress = 0
        self.latest = {}
        self.reset_diagnostics = []
        self.deadline_ts = task.get('deadline_ts') or float('inf')
        self.model_hashes = {}
        write(self.directory / 'task.json', task)

    def check_deadline(self):
        if time.time() >= self.deadline_ts:
            raise Deadline('Numerical deadline reached')
        if (Path(self.task['output']) / 'STOP').exists():
            raise Deadline('Cooperative STOP requested')

    def progress(self, force=False, **values):
        self.latest.update(values)
        if 'training_calls' in values:
            self.training_calls = max(self.training_calls, int(values['training_calls']))
        self.check_deadline()
        now = time.monotonic()
        if force or now - self.last_progress >= 10:
            row = dict(job_id=self.task['job_id'], pid=os.getpid(), state='running',
                updated_utc=utc(), elapsed_seconds=now-self.begin,
                training_calls=self.training_calls, report_only_calls=self.report_calls, diagnostic_calls=self.diagnostic_calls)
            row.update(self.latest)
            write(self.directory / 'progress.json', row)
            self.last_progress = now

    def finish(self, result):
        row = dict(job_id=self.task['job_id'], kind=self.task['kind'], cell=self.task['cell'],
            seed=self.task['seed'], split=self.task['split'], suite=self.task['suite'],
            level=self.task.get('level'), method=self.task.get('method'),
            completed_utc=utc(), cpu_seconds=time.process_time()-self.cpu_begin,
            wall_seconds=time.monotonic()-self.begin, training_calls=self.training_calls,
            report_only_calls=self.report_calls, diagnostic_calls=self.diagnostic_calls, model_hashes=self.model_hashes,
            task_hash=digest(self.task))
        row.update(result)
        write(self.directory / 'reset_diagnostics.json', self.reset_diagnostics)
        row['reset_diagnostics_path'] = str(self.directory / 'reset_diagnostics.json')
        write(self.directory / 'result.json', row)
        write(self.directory / 'progress.json', dict(job_id=self.task['job_id'], state=row['status'],
            updated_utc=utc(), training_calls=self.training_calls,
            report_only_calls=self.report_calls, diagnostic_calls=self.diagnostic_calls, pid=os.getpid()))
        return row
