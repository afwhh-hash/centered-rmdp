#!/usr/bin/env python3
"""Deadline-bounded, prioritized Garnet and application calibration/evaluation."""
from .common import *
import argparse
import fcntl
import traceback
from collections import OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from .worker import execute

LEVELS = ('original', 'early', 'target_seeking')


def balanced_tasks(tasks):
    groups = OrderedDict()
    for task in tasks:
        groups.setdefault((task['cell']['cell_id'], task['seed']), deque()).append(task)
    result = []
    while any(groups.values()):
        for queue in groups.values():
            for _ in range(2):
                if queue:
                    result.append(queue.popleft())
    return result


def residual_value(row, key):
    value=row.get(key,{}).get('q_error_certificate')
    return float(value) if value is not None and np.isfinite(value) and value>=0 else float('inf')


def select(rows, required_seeds, n=1, warm=False):
    groups = {}
    for row in rows:
        task = row['_task']
        if task['split'] != 'development':
            raise ValueError('Held-out data cannot select steps')
        groups.setdefault(task['candidate_index'], []).append(row)
    ranked = []
    for index, candidates in groups.items():
        if sorted(r['_task']['seed'] for r in candidates) != sorted(required_seeds):
            continue
        if not all(r['status'] == 'completed' and r.get('checks_passed') for r in candidates):
            continue
        if warm:
            vals = [r['certificate']/r['_task']['cell']['alpha'] for r in candidates]
            if not all(np.isfinite(v) for v in vals):
                continue
            hits = sum(v <= .1 for v in vals)
            score = (-hits, float(np.mean(np.log10(np.maximum(vals, .1)))),
                     sum(r['training_calls'] for r in candidates), index)
        else:
            vals = [max(residual_value(r,'quality'),residual_value(r,'last_quality')) for r in candidates]
            if not all(np.isfinite(v) for v in vals):
                continue
            score = (float(np.mean(np.log10(np.maximum(vals, 1e-14)))), max(vals), index)
        ranked.append((score, dict(candidate_index=index, steps=candidates[0]['_task']['steps'],
            score=list(score), development_values=vals,
            job_ids={str(r['_task']['seed']): r['job_id'] for r in candidates})))
    return [entry for _, entry in sorted(ranked, key=lambda p: p[0])[:n]]


def handoff(result, level, alpha):
    """An unavailable domain is distinct from a valid threshold-miss fallback."""
    if not result or result.get('status') != 'completed' or not result.get('checks_passed'):
        return dict(source_snapshot=None, handoff_fallback=False,
                    requested_target_hit=False, unavailable_reason='Source domain or calibration unavailable')
    threshold = None if level.startswith('bellman_') else {'original': None, 'early': 1., 'target_seeking': .1}[level]
    snapshots = result.get('snapshots', {})
    if level.startswith('bellman_'):
        path = snapshots.get('bellman')
    elif level == 'original':
        path = snapshots.get('original')
    elif level == 'early':
        path = snapshots.get('intermediate') or snapshots.get('terminal')
    else:
        path = snapshots.get('terminal')
    if not path or not Path(path).is_file():
        return dict(source_snapshot=None, handoff_fallback=False,
                    requested_target_hit=False, unavailable_reason='Snapshot unavailable')
    snap = read(path)
    if not snap.get('domain_valid') or not snap.get('checks_passed'):
        return dict(source_snapshot=None, handoff_fallback=False,
                    requested_target_hit=False, unavailable_reason='Invalid snapshot')
    hit = threshold is None or snap['certificate']/alpha <= threshold
    return dict(source_snapshot=path, handoff_fallback=not hit, requested_target_hit=hit,
        requested_threshold=threshold, actual_b_over_alpha=snap['certificate']/alpha,
        source_calls=snap['source_calls'], source_job=result['job_id'],
        source_stop_reason=result.get('stop_reason'))


class Study:
    def __init__(self, args):
        self.output = args.output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = (self.output/'run.lock').open('a+')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.design = read(self.output/'frozen_design.json')
        self.anchors = read(self.output/'anchors.json')
        self.manifest = read(self.output/'manifest.json')
        self.full_grid = self.manifest['cells']
        self.grid = list(self.full_grid)
        self.controller = self.design.get('warm', {}).get('controller', 'fixed')
        if self.controller not in ('fixed', 'restart'):
            raise ValueError('Unknown warm controller in frozen design')
        self.block = 'setup'
        self.phase_started_epoch = time.time()
        self.compute_deadline = self.design.get('numerical_deadline_ts') or (self.design.get('hard_deadline_ts')-self.design.get('reporting_reserve_seconds',1500) if self.design.get('hard_deadline_ts') else float('inf'))
        self.task_deadline = self.compute_deadline
        self.workers = min(args.workers, 12)
        self.started = self.manifest['start_epoch']
        self.phase = 'starting'
        self.phase_done = self.phase_total = 0
        self.records = {}
        self.fingerprints = {}
        self.active = []
        self.phases = []
        self.warm_choices = {}
        self.choices = {}
        self.pool = None
        self.methods = self.design['methods']
        self.ceiling = self.design['prospective_compute']['overall_safety_ceiling_queries']

    def seeds(self, cell, split):
        return seeds(self.design, cell, split)

    def task(self, kind, cell, seed, split, suite, label, **extras):
        return dict(job_id=f'{cell["cell_id"]}--s{seed}--{label}', output=str(self.output),
            kind=kind, cell=cell, seed=seed, split=split, suite=suite,
            log_every_queries=self.design['evaluation']['regular_checkpoint_spacing_queries_approximately'],
            total_checkpoints=self.design['evaluation']['shared_total_budget_checkpoints'],
            policy_checkpoints=self.design['evaluation']['policy_total_budget_checkpoints'],
            deadline_ts=self.task_deadline, domain_xi=cell.get('domain_xi',.15),
            require_temperature_floor=cell.get('require_temperature_floor',False), **extras)

    def warm_config(self):
        warm = self.design['warm']
        return dict(target_b_over_alpha=.1, acceptance=warm['acceptance'],
            stall_window_queries=warm['stall_window_queries'],
            stall_nonimproving_windows=warm['nonimproving_windows_after_baseline'],
            stall_min_relative_improvement=warm['min_relative_improvement'],
            restart_step_multipliers=warm['restart_multipliers'])

    def warm_task(self, cell, seed, split, suite, label, steps, budget, **extras):
        controller = extras.pop('controller', self.controller)
        return self.task('warm', cell, seed, split, suite, label, controller=controller,
            steps=steps, budget=budget, short_budget=budget, log_every=250,
            warm_config=self.warm_config(), **extras)

    def original_task(self, cell, seed, split, bridge=False):
        task = self.warm_task(cell, seed, split, 'reset_bridge' if bridge else 'original_bank',
            'bridge' if bridge else f'original-{split}', dict(eta=.01, beta=.1), 3)
        task['kind'] = 'bridge' if bridge else 'original'
        return task

    def status(self, state='running', error=None):
        values = list(self.records.values())
        counts = {key: sum(r.get(key, r.get(fallback, 0)) for r in values)
                  for key, fallback in [('physical_training_calls', 'training_calls'),
                                        ('physical_report_calls', 'report_only_calls'),
                                        ('physical_diagnostic_calls', 'diagnostic_calls')]}
        row = dict(state=state, phase=self.phase, phase_done=self.phase_done,
            phase_total=self.phase_total, phase_started_epoch=self.phase_started_epoch,
            numerical_deadline_ts=None if not np.isfinite(self.compute_deadline) else self.compute_deadline, completed_jobs=len(values), active_jobs=self.active,
            updated_utc=utc(), elapsed_seconds=time.time()-self.started, workers=self.workers,
            training_calls=counts['physical_training_calls'], report_only_calls=counts['physical_report_calls'],
            diagnostic_calls=counts['physical_diagnostic_calls'], warm_controller=self.controller,
            numerical_stops=sum(r['status'] == 'numerical_stop' for r in values),
            evaluation_failures=sum(r.get('evaluation_status')=='numerical_stop' for r in values),
            execution_failures=sum(r['status'] == 'execution_failure' for r in values),
            unavailable=sum('unavailable' in r['status'] for r in values),
            reused_jobs=sum('reused_from' in r for r in values), phases=self.phases,
            total_budget=self.design['evaluation']['total_queries_per_solve'],
            planned_cases=self.design['counts']['primary_evaluation_parameter_cases'],
            planned_evaluation_trajectories=self.design['counts']['primary_evaluation_trajectories_before_deduplication'],
            monitor_url=self.manifest.get('monitor_url'), error=error)
        write(self.output/'status.json', row)

    def fingerprint(self, task):
        if task.get('skip_reason'):
            return task['job_id']
        ignore = {'job_id', 'output', 'split', 'suite', 'candidate_index', 'level',
                  'reference_path', 'requested_target_hit', 'requested_threshold',
                  'handoff_fallback', 'actual_b_over_alpha', 'source_calls', 'source_job',
                  'source_stop_reason', 'source_snapshot', 'unavailable_reason'}
        key = {k: v for k, v in task.items() if k not in ignore}
        if task['kind'] == 'refinement':
            snap = read(task['source_snapshot'])
            key['source'] = {k: snap[k] for k in ('center', 'certificate', 'c', 'source_calls')}
            if task.get('initialization_variant') == 'carry_all':
                # Equal centers need not imply equal carried primal-dual points.
                with np.load(snap['state_file']) as state:
                    key['source']['point_hash'] = digest(
                        {name: state['point_'+name] for name in ('y', 'q', 'mu', 'lam')})
        return digest(key)

    def skipped(self, task, status, reason):
        directory = self.output/'jobs'/task['job_id']
        write(directory/'task.json', task)
        row = dict(job_id=task['job_id'], kind=task['kind'], cell=task['cell'], seed=task['seed'],
            split=task['split'], suite=task['suite'], level=task.get('level'), method=task.get('method'),
            status=status, checks_passed=False, training_calls=0, report_only_calls=0,
            wall_seconds=0, cpu_seconds=0, completed_utc=utc(), reason=reason, task_hash=digest(task))
        write(directory/'result.json', row)
        return row

    def stage(self, name, tasks):
        if time.time() >= self.compute_deadline:
            raise Deadline('Numerical deadline: preserving reporting buffer')
        name = self.block+'--'+name
        self.phase_started_epoch = time.time()
        tasks = balanced_tasks(tasks)
        self.phase, self.phase_total, self.phase_done = name, len(tasks), 0
        write(self.output/'plans'/(name+'.json'), tasks)
        self.status()
        pending, rows, active, waiting = deque(tasks), [], {}, []

        def accept(task, row, key=None):
            self.records[task['job_id']] = row
            rows.append(dict(row, _task=task))
            self.phase_done += 1
            if key is not None:
                self.fingerprints[key] = task['job_id']

        while pending or active or waiting:
            if (self.output/'STOP').exists():
                raise Deadline('Cooperative STOP requested')
            if time.time() >= self.compute_deadline:
                pending.clear()
                waiting.clear()
                if not active:
                    raise Deadline('Numerical deadline: preserving reporting buffer')
            while pending and len(active) < self.workers:
                task = pending.popleft()
                path = self.output/'jobs'/task['job_id']/'result.json'
                if path.exists():
                    prior = read(path)
                    if prior.get('task_hash') != digest(task):
                        raise RuntimeError('Saved task differs from frozen task: '+task['job_id'])
                    if prior['status'] in ('execution_failure', 'interrupted'):
                        raise RuntimeError('Interrupted/defective attempt requires explicit recovery: '+task['job_id'])
                    accept(task, prior, self.fingerprint(task))
                    continue
                if task.get('skip_reason'):
                    accept(task, self.skipped(task, 'calibration_unavailable', task['skip_reason']))
                    continue
                key = self.fingerprint(task)
                if key in self.fingerprints:
                    source = self.records[self.fingerprints[key]]
                    row = dict(source, job_id=task['job_id'], split=task['split'], suite=task['suite'],
                        level=task.get('level'), method=task.get('method'), task_hash=digest(task),
                        physical_training_calls=0, physical_report_calls=0, physical_diagnostic_calls=0, cpu_seconds=0, wall_seconds=0,
                        reused_from=source['job_id'], handoff_fallback=task.get('handoff_fallback', False),
                        requested_target_hit=task.get('requested_target_hit'))
                    write(path.parent/'task.json', task)
                    write(path, row)
                    accept(task, row)
                    continue
                if any(key == value[1] for value in active.values()):
                    waiting.append(task)
                    continue
                spent = self.manifest.get('preflight_queries', 0) + sum(r.get('physical_training_calls', r.get('training_calls', 0)) +
                            r.get('physical_report_calls', r.get('report_only_calls', 0))
                            for r in self.records.values())
                reserve = sum(t.get('budget', 0)+(40000 if t.get('evaluate') else 10001 if t['kind']=='reference' else 0)
                              for t, _ in active.values())
                request = task.get('budget', 0)+(40000 if task.get('evaluate') else 10001 if task['kind']=='reference' else 0)
                if spent+reserve+request > self.ceiling:
                    raise RuntimeError('Whole-study safety ceiling would be exceeded')
                active[self.pool.submit(execute, task)] = (task, key)
            self.active = [task['job_id'] for task, _ in active.values()]
            self.status()
            if not active:
                pending.extend(waiting)
                waiting = []
                continue
            done, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                task, key = active.pop(future)
                row = future.result()
                accept(task, row, key)
                if row['status'] == 'execution_failure':
                    raise RuntimeError(f'{row["status"]} in {task["job_id"]}: {row.get("error")}')
            pending.extend(waiting)
            waiting = []
        if time.time() >= self.compute_deadline:
            raise Deadline('Numerical deadline: preserving reporting buffer')
        self.phases.append(dict(name=name, total=len(tasks), completed=len(rows),
            valid=sum(r.get('checks_passed', False) for r in rows)))
        self.active = []
        self.status()
        print(utc(), name, len(rows), flush=True)
        return rows

    def original_sources(self, split):
        self.stage(f'{"01" if split=="development" else "06"}-original-{split}',
            [self.original_task(c, s, split) for c in self.grid for s in self.seeds(c, split)])

    def warm_calibration(self):
        cfg = self.design['warm']
        tasks = []
        for cell in self.grid:
            anchor = self.anchors[cell['cell_id']]['warm']
            pairs = [dict(eta=anchor['eta']*em, beta=anchor['beta']*bm)
                     for em in cfg['calibration_eta_multipliers'] for bm in cfg['calibration_beta_multipliers']]
            for index, steps in enumerate(pairs):
                for seed in self.seeds(cell, 'development'):
                    tasks.append(self.warm_task(cell, seed, 'development', 'warm_screen',
                        f'warm-screen-{index}', steps, cfg['screen_queries'], candidate_index=index))
        screened = self.stage('02-warm-screens', tasks)
        tasks = []
        for cell in self.grid:
            group = [r for r in screened if r['cell']==cell]
            for choice in select(group, self.seeds(cell, 'development'), cfg['finalists'], warm=True):
                for seed in self.seeds(cell, 'development'):
                    tasks.append(self.warm_task(cell, seed, 'development', 'warm_confirm',
                        f'warm-confirm-{choice["candidate_index"]}', choice['steps'],
                        cell.get('warm_cap', cfg['cap_by_gamma'][str(cell['gamma'])]), candidate_index=choice['candidate_index']))
        confirmed = self.stage('03-warm-confirmations', tasks)
        for cell in self.grid:
            selected = select([r for r in confirmed if r['cell']==cell], self.seeds(cell, 'development'), warm=True)
            self.warm_choices[cell['cell_id']] = selected[0] if selected else None
        write(self.output/'warm_choices.json', dict(frozen_utc=utc(), choices=self.warm_choices,
                                                   selection='development only'))

    def source(self, cell, seed, split, level):
        if level.startswith('bellman_'):
            row = self.records.get(f'{cell["cell_id"]}--s{seed}--{level}-{split}')
        elif level == 'original':
            row = self.records.get(f'{cell["cell_id"]}--s{seed}--original-{split}')
        else:
            choice = self.warm_choices[cell['cell_id']]
            if not choice:
                row = None
            elif split == 'development':
                row = self.records.get(choice['job_ids'][str(seed)])
            else:
                row = self.records.get(f'{cell["cell_id"]}--s{seed}--warm-evaluation')
        return handoff(row, level, cell['alpha'])

    def refinement_task(self, cell, seed, split, suite, label, level, method, steps, budget,
                        equal_total=False, **extras):
        source = self.source(cell, seed, split, level)
        cfg = self.design['refinement']
        initialization = cfg.get('bellman_initialization' if level.startswith('bellman_')
                                 else 'warm_initialization', 'fresh_reset')
        task = self.task('refinement', cell, seed, split, suite, label,
            level=level, method=method, steps=steps, budget=budget,
            initialization_variant=initialization,
            equal_total_budget=equal_total, evaluate=split=='evaluation', **source, **extras)
        if not source['source_snapshot']:
            task['skip_reason'] = source['unavailable_reason']
        if steps is None:
            task['skip_reason'] = 'No valid development calibration for this handoff and method'
        if split == 'evaluation':
            ref = self.records.get(f'{cell["cell_id"]}--s{seed}--reference')
            if not ref or not ref.get('checks_passed'):
                task['skip_reason'] = 'Evaluation reference unavailable'
            else:
                task['reference_path'] = ref['reference_path']
        return task

    def refinement_calibration(self):
        cfg = self.design['refinement']
        tasks = []
        for cell in self.grid:
            for level in levels_for_cell(self.design, cell):
                required = self.seeds(cell, 'development')
                sources_available = all(self.source(cell, s, 'development', level)['source_snapshot'] for s in required)
                for method in self.methods:
                    anchor = self.anchors[cell['cell_id']]['by_level'][level][method]
                    pairs = [dict(eta=anchor['eta']*em, beta=anchor['beta']*bm)
                             for em in cfg['eta_multipliers'] for bm in cfg['beta_multipliers']]
                    for index, steps in enumerate(pairs):
                        for seed in required:
                            task = self.refinement_task(cell, seed, 'development', 'refinement_screen',
                                f'screen-{level}-{method}-{index}', level, method, steps,
                                cell.get('refinement_screen',cfg['screen_queries']), candidate_index=index)
                            if not sources_available:
                                task['skip_reason'] = 'A required development source is unavailable'
                            tasks.append(task)
        screened = self.stage('04-refinement-screens', tasks)
        tasks = []
        for cell in self.grid:
            for level in levels_for_cell(self.design, cell):
                for method in self.methods:
                    group = [r for r in screened if r['cell']==cell and r['_task']['level']==level and r['_task']['method']==method]
                    for choice in select(group, self.seeds(cell, 'development'), cell.get('refinement_finalists',cfg['finalists'])):
                        for seed in self.seeds(cell, 'development'):
                            tasks.append(self.refinement_task(cell, seed, 'development', 'refinement_confirm',
                                f'confirm-{level}-{method}-{choice["candidate_index"]}', level, method,
                                choice['steps'], cell.get('refinement_confirmation',12000),
                                equal_total=False, candidate_index=choice['candidate_index']))
        confirmed = self.stage('05-refinement-confirmations', tasks)
        for cell in self.grid:
            entry = self.choices[cell['cell_id']] = {}
            for level in levels_for_cell(self.design, cell):
                entry[level] = {}
                for method in self.methods:
                    group = [r for r in confirmed if r['cell']==cell and r['_task']['level']==level and r['_task']['method']==method]
                    selected = select(group, self.seeds(cell, 'development'))
                    entry[level][method] = selected[0] if selected else None
        write(self.output/'frozen_choices.json', dict(frozen_utc=utc(), warm=self.warm_choices,
            refinement=self.choices, development_seeds=self.design['garnet']['development_seeds'],
            calibration_by_cell={c['cell_id']:dict(
                development_seeds=self.seeds(c,'development'),
                evaluation_seeds=self.seeds(c,'evaluation'),
                scope=c.get('calibration_scope','disjoint_development_and_evaluation_seeds'))
                for c in self.full_grid},
            selection='Calibration certificates only; applications explicitly in-sample; unavailable selectors remain explicit'))

    def evaluation(self):
        self.original_sources('evaluation')
        self.bellman_sources('evaluation')
        tasks = []
        for cell in self.grid:
            choice = self.warm_choices[cell['cell_id']]
            for seed in self.seeds(cell, 'evaluation'):
                task = self.warm_task(cell, seed, 'evaluation', 'warm_evaluation', 'warm-evaluation',
                    choice['steps'] if choice else None,
                    cell.get('warm_cap',self.design['warm']['cap_by_gamma'][str(cell['gamma'])]))
                if choice is None:
                    task['skip_reason'] = 'No valid warm calibration'
                tasks.append(task)
        self.stage('07-evaluation-warm-bank', tasks)
        self.stage('08-evaluation-references', [self.task('reference', c, s, 'evaluation', 'references',
            'reference', budget=0) for c in self.grid for s in self.seeds(c, 'evaluation')])
        tasks = []
        for cell in self.grid:
            for seed in self.seeds(cell, 'evaluation'):
                for level in levels_for_cell(self.design, cell):
                    for method in self.methods:
                        choice = self.choices[cell['cell_id']][level][method]
                        tasks.append(self.refinement_task(cell, seed, 'evaluation', 'evaluation',
                            f'evaluation-{level}-{method}', level, method,
                            choice['steps'] if choice else None,
                            cell.get('total_budget',self.design['evaluation']['total_queries_per_solve']), equal_total=True))
        assert len(tasks) == sum(len(self.seeds(c,'evaluation'))*len(levels_for_cell(self.design,c))*len(self.methods) for c in self.grid)
        self.stage('09-evaluation-refinements', tasks)

    def bellman_sources(self, split):
        tasks=[]
        for cell in self.grid:
            for level in levels_for_cell(self.design,cell):
                if level.startswith('bellman_'):
                    k=int(level.split('_')[1])
                    for seed in self.seeds(cell,split):
                        tasks.append(self.task('bellman_center',cell,seed,split,'bellman_centers',
                            f'{level}-{split}',bellman_backups=k,budget=k+1))
        if tasks:
            self.stage('bellman-centers-'+split,tasks)
