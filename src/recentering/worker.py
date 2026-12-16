"""OE/MP with algorithmic work separated from read-only monitoring.

``training_calls`` counts only envelope/Bellman calls used to construct or update
the solver. ``diagnostic_calls`` counts periodic residual/feasibility checks;
``report_calls`` counts reference and policy evaluation. Monitoring frequency
therefore never changes the number of optimization updates at a fixed budget.
"""
try:
    from .common import *
except ImportError:
    from common import *
import traceback
from scipy.special import xlogy
from rmdp.core import Point, SaddleOracle, build_domain, prox, recover, bellman
from rmdp.comparison import domain_contains_relative
try:
    from .diagnostics import reset_with_diagnostics
except ImportError:
    from diagnostics import reset_with_diagnostics


class CountedOracle(SaddleOracle):
    def __init__(self, job, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.job = job
        self.last_y = self.last_envelope = None

    def envelope(self, y):
        self.job.check_deadline()
        before = self.envelope_calls
        try:
            result = super().envelope(y)
            self.last_y = np.array(y, copy=True)
            self.last_envelope = np.array(result[0], copy=True)
            return result
        finally:
            self.job.training_calls += self.envelope_calls-before


def quality(job, mdp, center, point, cached_oracle=None):
    """Exact Q residual and feasibility; any new solves are monitoring-only.

    An envelope at y supplies the inequality check. It supplies the recovered-Q
    Bellman residual only when y equals A q exactly; otherwise a different value
    vector is needed. The corrected last iterate is normally not the point just
    evaluated by OE/MP, so it is not generally free to evaluate its residual.
    """
    job.check_deadline()
    recovered = recover(mdp, center, point)
    aggregate_q = np.sum(mdp.prior*point.q, axis=1)
    cached_y = getattr(cached_oracle, 'last_y', None)
    cached_m = getattr(cached_oracle, 'last_envelope', None)
    before = getattr(job, 'diagnostic_calls', 0)
    reused = 0
    if cached_y is not None and np.array_equal(aggregate_q, cached_y):
        target = center[:, None] + mdp.alpha*np.log(cached_m)
        reused += 1
    else:
        job.diagnostic_calls = getattr(job, 'diagnostic_calls', 0) + 1
        _, target = bellman(mdp, recovered['v'])
    if cached_y is not None and np.array_equal(point.y, cached_y):
        m = cached_m
        reused += 1
    elif np.array_equal(point.y, aggregate_q):
        m = np.exp((target-center[:, None])/mdp.alpha)
        reused += 1
    else:
        diagnostic_oracle = SaddleOracle(mdp, center)
        try:
            m, _ = diagnostic_oracle.envelope(point.y)
        finally:
            job.diagnostic_calls = getattr(job, 'diagnostic_calls', 0) + diagnostic_oracle.envelope_calls
    residual = float(np.max(np.abs(target-recovered['q'])))
    result = dict(q_bellman_residual=residual, q_error_certificate=residual/(1-mdp.gamma),
        equality_residual=float(np.max(np.abs(point.y-aggregate_q))),
        inequality_violation=float(max(0., np.max(point.q-m))),
        additional_diagnostic_calls=getattr(job, 'diagnostic_calls', 0)-before,
        reused_envelope_checks=reused, diagnostic_status='completed')
    if not all(np.isfinite(result[k]) for k in ('q_bellman_residual',
            'q_error_certificate', 'equality_residual', 'inequality_violation')):
        raise FloatingPointError('Nonfinite diagnostic')
    return result


def save_point(path, center, certificate, point):
    path = Path(path)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, center=center, certificate=certificate,
        y=point.y, q_lifted=point.q, mu=point.mu, lam=point.lam)
    temporary.replace(path)


def reference_job(job, mdp):
    v = np.zeros(mdp.n_states)
    for k in range(10000):
        job.check_deadline()
        job.report_calls += 1
        nxt, _ = bellman(mdp, v)
        if np.max(np.abs(nxt-v))/(1-mdp.gamma) <= 1e-11:
            v = nxt
            break
        v = nxt
    else:
        raise FloatingPointError('Reference did not converge')
    job.report_calls += 1
    tv, q = bellman(mdp, v)
    certificate = float(np.max(np.abs(tv-v))/(1-mdp.gamma))
    np.savez_compressed(job.directory/'reference.npz', v=v, q=q)
    return dict(status='completed', checks_passed=True, certificate=certificate,
        iterations=k+1, reference_path=str(job.directory/'reference.npz'))


def q_measure(mdp, center, point, reference):
    delta = recover(mdp, center, point)['q'] - reference['q']
    offset = float((delta.max()+delta.min())/2)
    return dict(q_error=float(np.max(np.abs(delta))), q_common_offset=offset,
        q_aligned_error=float(np.max(np.abs(delta-offset))))


def measure(job, mdp, center, point, reference):
    pi = recover(mdp, center, point)['policy']
    penalty = mdp.alpha*np.sum(xlogy(pi, pi/mdp.prior), axis=1)
    v = np.zeros(mdp.n_states)
    for k in range(10000):
        job.check_deadline()
        job.report_calls += 1
        _, q = bellman(mdp, v)
        nxt = np.sum(pi*q, axis=1)-penalty
        certificate = float(np.max(np.abs(nxt-v))/(1-mdp.gamma))
        v = nxt
        if certificate <= 1e-11:
            break
    else:
        raise FloatingPointError('Policy evaluation did not converge')
    return dict(q_measure(mdp, center, point, reference),
        policy_loss=float(np.max(np.abs(reference['v']-v))), policy_evaluation_certificate=certificate)


def bellman_center_job(job, mdp):
    """A baseline center obtained by a declared number of full Bellman backups.

    The extra evaluation certifies the resulting center. Its actual cost is
    charged, while domain validity reuses that Bellman information algebraically.
    Refinement subsequently performs its usual, charged three-call setup/reset.
    """
    try:
        from .models import initial_center_for_model, check_domain
    except ImportError:
        from models import initial_center_for_model, check_domain
    backups = int(job.task['bellman_backups'])
    if backups < 0:
        raise RuntimeError('Invalid task: Bellman backup count must be nonnegative')
    center = np.array(initial_center_for_model(mdp), copy=True)
    completed_backups = 0
    certified_center = target_q = certificate = None
    status, stop_reason = 'completed', None
    final_certificate_calls = 0
    try:
        for _ in range(backups):
            job.check_deadline()
            job.training_calls += 1
            next_center, target_q = bellman(mdp, center)
            certified_center = center.copy()
            certificate = float(np.max(np.abs(next_center-center))/(1-mdp.gamma))
            center = next_center
            completed_backups += 1
        job.check_deadline()
        job.training_calls += 1
        final_certificate_calls = 1
        next_center, target_q = bellman(mdp, center)
        certificate = float(np.max(np.abs(next_center-center))/(1-mdp.gamma))
        center_backups = completed_backups
    except Deadline as exc:
        status, stop_reason = 'deadline_censored', str(exc)
        if certified_center is None:
            return dict(status=status, stop_reason=stop_reason, checks_passed=False,
                training_calls=job.training_calls, bellman_backups=backups,
                completed_bellman_backups=0, snapshots={})
        # The last performed backup already certifies the preceding center.
        # Retain that valid partial center without spending another evaluation.
        center = certified_center
        center_backups = completed_backups-1
    xi = float(job.task.get('domain_xi', .15))
    log_m = (target_q-center[:,None])/mdp.alpha
    width = certificate/mdp.alpha
    # Same representability requirements as the sufficient domain builder.
    finite = bool(np.isfinite(certificate) and np.all(np.isfinite(center)) and
        2*width <= 650 and np.max(np.abs(log_m)) <= 700 and
        np.max(log_m+mdp.gamma*width+xi) < np.log(np.finfo(float).max) and
        np.min(log_m-mdp.gamma*width-xi) > np.log(np.finfo(float).tiny))
    validation = check_domain(mdp, center, certificate, xi)
    directory = job.directory/'snapshots'
    directory.mkdir(parents=True, exist_ok=True)
    name = 'bellman' if status == 'completed' else 'partial_bellman'
    path = directory/(name+'.json')
    metadata = dict(name=name, center=center.tolist(), c=np.ones(mdp.n_states).tolist(),
        certificate=certificate, source_calls=job.training_calls,
        training_calls=job.training_calls, bellman_backups=backups,
        completed_bellman_backups=completed_backups, center_bellman_backups=center_backups,
        residual_certificate_calls=final_certificate_calls, domain_valid=finite, checks_passed=finite,
        domain_validation=validation, domain_xi=xi, status=status,
        target_reached=certificate <= .1*mdp.alpha,
        initialization='declared Bellman backups from model initial center')
    write(path, metadata)
    return dict(status=status if finite else 'domain_unavailable', stop_reason=stop_reason,
        checks_passed=finite, preparation_completed=status == 'completed',
        training_calls=job.training_calls, source_calls=job.training_calls,
        center=center.tolist(), certificate=certificate, bellman_backups=backups,
        completed_bellman_backups=completed_backups, center_bellman_backups=center_backups,
        snapshots={name:str(path.resolve()), 'terminal':str(path.resolve())},
        domain_validation=validation, target_reached=metadata['target_reached'],
        cost_breakdown={'bellman_backups':completed_backups,
                        'final_certificate':final_certificate_calls})


def refine_job(job, mdp):
    task = job.task
    if task['method'] not in ('oe', 'mp'):
        raise RuntimeError('Invalid task: unknown refinement method')
    # Explicit tasks select carrying; retain legacy behavior for older callers.
    initialization = task.get('initialization_variant', 'fresh_reset')
    if initialization not in ('carry_all', 'fresh_reset'):
        raise RuntimeError('Invalid task: unsupported handoff initialization')
    required_setup = 1 if initialization == 'carry_all' else 3
    per_update = 1 if task['method'] == 'oe' else 2
    snap = read(task['source_snapshot'])
    if not snap.get('domain_valid') or not snap.get('checks_passed'):
        raise RuntimeError('Invalid task: source snapshot failed the handoff contract')
    center = np.array(snap['center'], dtype=float)
    certificate = float(snap['certificate'])
    c = np.array(snap.get('c', np.ones(mdp.n_states)), dtype=float)
    warm_calls = int(snap['source_calls'])
    limit = int(task['budget']) - (warm_calls if task.get('equal_total_budget') else 0)
    if limit < required_setup+per_update:
        return dict(status='budget_unavailable', checks_passed=False,
                    training_calls=0, warm_calls=warm_calls)
    xi = float(task.get('domain_xi', .15))
    try:
        from .models import check_domain
    except ImportError:
        from models import check_domain
    domain_validation = check_domain(mdp, center, certificate, xi)
    if task.get('require_temperature_floor') and not domain_validation.get('temperature_floor_certified', False):
        return dict(status='domain_condition_unavailable', checks_passed=False,
            domain_validation=domain_validation, warm_calls=warm_calls, training_calls=0,
            center_certificate=certificate, b_over_alpha=certificate/mdp.alpha)
    setup = CountedOracle(job, mdp, center, c=c)
    domain = build_domain(setup, certificate, xi=xi)
    initialization_diagnostics = dict(variant=initialization,
        state_center_unchanged=True, oe_memory_restarted=True)
    if initialization == 'carry_all':
        with np.load(snap['state_file']) as state:
            if not np.array_equal(state['center'], center) or not np.array_equal(state['c'], c):
                raise RuntimeError('Carried state has a different center or objective weights')
            carried = Point(*(state['point_'+name].copy() for name in ('y', 'q', 'mu', 'lam')))
        expected_shapes = ((mdp.n_states,), mdp.reward.shape,
                           (mdp.n_states,), mdp.reward.shape)
        if any(a.shape != shape or not np.all(np.isfinite(a))
               for a, shape in zip(carried.blocks(), expected_shapes)):
            raise RuntimeError('Invalid carried primal-dual state')
        z = domain.project(carried)
        initialization_diagnostics.update(
            carried_projection_max=float(max(np.max(np.abs(a-b))
                for a, b in zip(z.blocks(), carried.blocks()))),
            identical_to_carried=bool(all(np.array_equal(a, b)
                for a, b in zip(z.blocks(), carried.blocks()))))
    else:
        m1, _ = setup.envelope(np.ones(mdp.n_states))
        z = domain.project(Point(np.ones(mdp.n_states), m1,
            np.zeros(mdp.n_states), np.zeros_like(mdp.reward)))
        z = domain.project(reset_with_diagnostics(setup, z, domain, job))
    initial = z.copy()
    setup_calls = job.training_calls
    oracle = CountedOracle(job, mdp, center, c=c)
    total = z.scaled(0.)
    cache = None
    history, points, last_points = [], [], []
    best = z.copy()
    best_quality = float('inf')
    best_iteration = iterations = 0
    reference = None
    if task.get('evaluate'):
        with np.load(task['reference_path']) as a:
            reference = {key: a[key].copy() for key in ('v', 'q')}

    def diagnostic(point, cached):
        try:
            return quality(job, mdp, center, point, cached)
        except (FloatingPointError, OverflowError, ValueError, np.linalg.LinAlgError) as exc:
            # Observational failures must not modify or terminate the update path.
            return dict(diagnostic_status='numerical_stop', diagnostic_error=str(exc),
                q_error_certificate=None)

    def checkpoint(point, last, monitor=True, announce=True):
        nonlocal best, best_quality, best_iteration
        cached = setup if iterations == 0 else oracle
        result = diagnostic(point, cached) if monitor else dict(
            diagnostic_status='deadline_censored', q_error_certificate=None)
        same_point = all(np.array_equal(a,b) for a,b in zip(point.blocks(), last.blocks()))
        last_result = dict(result) if same_point or not monitor else diagnostic(last, cached)
        cert = result.get('q_error_certificate')
        if cert is not None and cert < best_quality:
            best, best_quality, best_iteration = point.copy(), cert, iterations
        if reference is not None:
            result.update(q_measure(mdp, center, point, reference))
            last_result.update(q_measure(mdp, center, last, reference))
        history.append(dict(iteration=iterations, training_calls=job.training_calls,
            refinement_calls=job.training_calls, update_calls=job.training_calls-setup_calls,
            pipeline_calls=warm_calls+job.training_calls,
            diagnostic_calls=getattr(job, 'diagnostic_calls', 0),
            **result, **{'last_'+k:v for k,v in last_result.items()}))
        points.append(point.copy())
        last_points.append(last.copy())
        save_point(job.directory/'checkpoint.npz', center, certificate, point)
        save_point(job.directory/'checkpoint_last.npz', center, certificate, last)
        write(job.directory/'checkpoint.json', dict(history=history,
            training_calls=job.training_calls, warm_calls=warm_calls, iteration=iterations,
            diagnostic_calls=getattr(job, 'diagnostic_calls', 0)))
        temporary = job.directory/'q_history.tmp.npz'
        np.savez_compressed(temporary,
            pipeline_calls=np.array([r['pipeline_calls'] for r in history]),
            refinement_calls=np.array([r['refinement_calls'] for r in history]),
            update_calls=np.array([r['update_calls'] for r in history]),
            iterations=np.array([r['iteration'] for r in history]),
            q=np.array([recover(mdp, center, p)['q'] for p in points]),
            q_last=np.array([recover(mdp, center, p)['q'] for p in last_points]))
        temporary.replace(job.directory/'q_history.npz')
        arrays = dict(center=center, certificate=certificate, iterations=iterations,
                      training_calls=job.training_calls, warm_calls=warm_calls)
        for name, saved in [('last', last), ('sum', total), ('cache', cache)]:
            if saved is not None:
                arrays.update({name+'_'+block: value for block, value in
                    zip(('y', 'q', 'mu', 'lam'), saved.blocks())})
        temporary = job.directory/'refinement_state.tmp.npz'
        np.savez_compressed(temporary, **arrays)
        temporary.replace(job.directory/'refinement_state.npz')
        if announce:
            job.progress(stage='refinement', method=task['method'], **history[-1])

    spacing = int(task.get('log_every_queries', 1000))
    if spacing <= 0:
        raise RuntimeError('Invalid task: checkpoint spacing must be positive')
    # Boundaries only select observations. No diagnostic calls are reserved or
    # deducted; changing their spacing must leave final states and counts equal.
    boundaries = set(range(spacing, limit+1, spacing)) | {limit}
    boundaries.update(int(b)-warm_calls for b in task.get('total_checkpoints', [])
                      if 0 < int(b)-warm_calls <= limit)
    status, stop_reason = 'completed', 'budget'
    try:
        checkpoint(z, z)
        for boundary in sorted(boundaries):
            updates = (boundary-job.training_calls)//per_update
            if updates < 1:
                continue
            for _ in range(updates):
                f, _ = oracle(z)
                if task['method'] == 'oe':
                    z = prox(z, f if cache is None else f.scaled(2).plus(cache, -1),
                             domain, **task['steps'])
                    cache, add = f, z
                else:
                    predictor = prox(z, f, domain, **task['steps'])
                    correction, _ = oracle(predictor)
                    z = prox(z, correction, domain, **task['steps'])
                    add = predictor
                total = total.plus(add)
                iterations += 1
            checkpoint(total.scaled(1/iterations), z)
    except Deadline as exc:
        # Preserve the most recent complete update. A paid first MP operator
        # call can precede the deadline without completing its correction.
        status, stop_reason = 'deadline_censored', str(exc)
        if not history or history[-1]['iteration'] != iterations or \
                history[-1]['training_calls'] != job.training_calls:
            checkpoint(total.scaled(1/iterations) if iterations else z, z,
                       monitor=False, announce=False)
    if iterations < 1 and status == 'completed':
        raise AssertionError('No complete update in an adequate refinement allowance')
    average = total.scaled(1/iterations) if iterations else z.copy()
    if job.training_calls > limit or not all(
            domain_contains_relative(domain, p) for p in (z, average, best)):
        raise AssertionError('Budget or domain contract violated')
    result = dict(status=status, stop_reason=stop_reason, checks_passed=True,
        optimization_completed=status == 'completed', method=task['method'], steps=task['steps'],
        initialization_variant=initialization, initialization_diagnostics=initialization_diagnostics,
        setup_calls=setup_calls, warm_calls=warm_calls, training_calls=job.training_calls,
        refinement_calls=job.training_calls, update_calls=job.training_calls-setup_calls,
        pipeline_calls=warm_calls+job.training_calls, diagnostic_calls=getattr(job, 'diagnostic_calls', 0),
        budget=task['budget'], unused_refinement_calls=limit-job.training_calls,
        center_certificate=certificate, b_over_alpha=certificate/mdp.alpha,
        target_reached=certificate <= .1*mdp.alpha, requested_target_hit=task.get('requested_target_hit'),
        handoff_fallback=task.get('handoff_fallback', False), iterations=iterations,
        incomplete_update_calls=job.training_calls-setup_calls-per_update*iterations,
        quality=history[-1],
        last_quality={key[5:]:value for key,value in history[-1].items() if key.startswith('last_')},
        initial_quality=history[0], history=history,
        best_quality=best_quality, best_checkpoint_iteration=best_iteration,
        domain_validation=domain_validation, domain_xi=xi,
        accounting_definition='algorithm = setup + updates; diagnostics and reference/policy evaluation excluded',
        average_definition='mean updated OE points / mean MP predictors in lifted coordinates',
        last_definition='current corrected iterate after the last complete update',
        domain_scales=dict(y_lower=domain.y_lower, y_upper=domain.y_upper,
            dual_bound=domain.dual_bound, q_lower_min=float(domain.q_lower.min()),
            q_upper_max=float(domain.q_upper.max())))
    for name, point in [('initial', initial), ('average', average), ('last', z), ('best', best)]:
        save_point(job.directory/(name+'.npz'), center, certificate, point)
    if reference is not None:
        result['measured'] = {name: q_measure(mdp, center, point, reference)
            for name, point in [('initial', initial), ('average', average), ('last', z), ('best', best)]}
    write(job.directory/'optimization_result.json', result)
    if reference is not None and status == 'completed':
        try:
            indices = {0, len(history)-1}
            selections = {}
            for budget in task.get('policy_checkpoints', []):
                available = [i for i, row in enumerate(history) if row['pipeline_calls'] <= budget]
                if available:
                    selections[str(budget)] = available[-1]
                    indices.add(available[-1])
            policies = {i: measure(job, mdp, center, points[i], reference) for i in sorted(indices)}
            last_policies = {i: measure(job, mdp, center, last_points[i], reference) for i in sorted(indices)}
            result['measured']['initial'] = policies[0]
            result['measured']['average'] = policies[len(history)-1]
            result['measured']['last'] = last_policies[len(history)-1]
            result.update(evaluation_status='completed',
                policy_checkpoints={budget: dict(policies[i], actual_calls=history[i]['pipeline_calls'])
                                    for budget, i in selections.items()},
                last_policy_checkpoints={budget: dict(last_policies[i], actual_calls=history[i]['pipeline_calls'])
                                         for budget, i in selections.items()})
            log_y = (reference['v']-center)/mdp.alpha
            log_q = (reference['q']-center[:, None])/mdp.alpha
            result['reference_primal_inside'] = bool(
                np.all(log_y >= np.log(domain.y_lower)-1e-10) and
                np.all(log_y <= np.log(domain.y_upper)+1e-10) and
                np.all(log_q >= np.log(domain.q_lower)-1e-10) and
                np.all(log_q <= np.log(domain.q_upper)+1e-10))
            if not result['reference_primal_inside']:
                raise AssertionError('Reference primal is outside the certified domain')
            for row in history:
                for prefix in ('', 'last_'):
                    cert = row.get(prefix+'q_error_certificate')
                    if cert is not None and row[prefix+'q_error'] > cert+1e-8:
                        raise AssertionError('Measured error exceeds the residual certificate')
        except Deadline as exc:
            # Optimization already finished and was saved. An interrupted
            # observational policy evaluation must not erase that result.
            result['evaluation_status'] = 'deadline_censored'
            result['evaluation_error'] = str(exc)
        except (FloatingPointError, OverflowError, ValueError, np.linalg.LinAlgError) as exc:
            result['evaluation_status'] = 'numerical_stop'
            result['evaluation_error'] = str(exc)
    elif reference is not None:
        result['evaluation_status'] = 'deadline_censored'
    return result


def execute(task):
    job = Job(task)
    try:
        job.check_deadline()
        if task['kind'] not in ('warm', 'original', 'bridge', 'bellman_center', 'reference', 'refinement'):
            raise RuntimeError('Invalid task: unknown job kind')
        if task['kind'] in ('warm', 'original', 'bridge', 'refinement'):
            steps = task.get('steps') or {}
            if any(not np.isfinite(steps.get(k, float('nan'))) or steps.get(k, 0) <= 0 for k in ('eta','beta')):
                raise RuntimeError('Invalid task: step sizes must be finite and positive')
        mdp = make_model(task['cell'], task['seed'])
        job.model_hashes = model_hashes(mdp)
        job.progress(force=True, stage=task['kind'])
        with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
            if task['kind'] in ('warm', 'original', 'bridge'):
                try:
                    from .warm import run_warm
                except ImportError:
                    from warm import run_warm
                result = run_warm(job, mdp)
            elif task['kind'] == 'bellman_center':
                result = bellman_center_job(job, mdp)
            elif task['kind'] == 'reference':
                result = reference_job(job, mdp)
            else:
                result = refine_job(job, mdp)
    except Deadline as exc:
        result = dict(status='interrupted', checks_passed=False, error=str(exc))
    except (FloatingPointError, OverflowError, ValueError, np.linalg.LinAlgError) as exc:
        result = dict(status='numerical_stop', checks_passed=False, error_type=type(exc).__name__,
            error=str(exc), traceback=traceback.format_exc())
    except Exception as exc:
        result = dict(status='execution_failure', checks_passed=False, error_type=type(exc).__name__,
            error=str(exc), traceback=traceback.format_exc())
    return job.finish(result)
