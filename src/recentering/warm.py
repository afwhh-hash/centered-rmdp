"""Strictly charged OE warming with fixed or predeclared restart dynamics.

Snapshots contain the complete OE state, including its previous operator and
any already-paid pending recentering at the short-budget boundary.
"""
from dataclasses import asdict
from pathlib import Path
import time

try:
    from .common import Deadline, write
except ImportError:
    from common import Deadline, write

import numpy as np

from rmdp.core import Point, aggregate, prox
try:
    from .diagnostics import reset_with_diagnostics
except ImportError:
    from diagnostics import reset_with_diagnostics
from rmdp.comparison import domain_contains_relative
try:
    from .models import initial_center_for_model, check_domain
except ImportError:
    from models import initial_center_for_model, check_domain
from rmdp.capped_warm_start import capped_domain
from rmdp.garnet_scaling import INACTIVE_GUARDS
from rmdp.followup_warm_start import BudgetedOracle, EnvelopeBudgetExhausted
from rmdp.solvers import WarmStartConfig

class StallWindows:
    """One baseline window, then the prescribed number of weak improvements."""
    def __init__(self, start, width=1000, patience=2, improvement=.01):
        self.start = start
        self.width = width
        self.patience = patience
        self.improvement = improvement
        self.best = float('inf')
        self.previous = None
        self.weak = 0
        self.windows = []

    def observe(self, calls, candidate):
        self.best = min(self.best, candidate)
        if calls - self.start < self.width:
            return False
        improvement = None
        if self.previous is not None:
            improvement = (self.previous - self.best) / max(self.previous, 1e-300)
            self.weak = self.weak + 1 if improvement < self.improvement else 0
        self.windows.append(dict(end_calls=calls, best=self.best,
                                 relative_improvement=improvement,
                                 nonimproving_windows=self.weak))
        self.previous = self.best
        self.best = float('inf')
        self.start = calls
        return self.weak >= self.patience


def run_warm(job, mdp):
    task = job.task
    wc = task.get('warm_config', {})
    budget = int(task.get('budget', wc.get('long_cap', 36000)))
    short_budget = min(budget, int(task.get('short_budget', wc.get('short_cap', 12000))))
    if not 3 <= short_budget <= budget:
        raise RuntimeError('Invalid task: warm budgets must permit the three-call initialization')
    controller = task.get('controller', 'fixed')
    if controller not in ('fixed', 'restart'):
        raise RuntimeError('Invalid task: unknown warm controller')
    steps = task['steps']
    cfg = WarmStartConfig(max_iterations=budget,
        center_tolerance=mdp.alpha * wc.get('target_b_over_alpha', .1),
        acceptance=wc.get('acceptance', .9), theta=1.,
        xi=float(task.get('domain_xi', wc.get('xi', .15))),
        eta=steps['eta'], beta=steps['beta'],
        log_every=task.get('log_every', 250))
    cfg.validate()
    directory = Path(job.directory)
    snapshot_dir = directory / 'snapshots'
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    center = initial_center_for_model(mdp)
    class TrackedOracle(BudgetedOracle):
        def envelope(self, y):
            job.check_deadline()
            try:
                return super().envelope(y)
            finally:
                job.training_calls = self.envelope_calls

    oracle = TrackedOracle(mdp, center, budget)
    begin = time.monotonic()
    eta, beta = cfg.eta, cfg.beta
    active_pair = (1., 1.)
    retry_pairs = [tuple(p) for p in wc.get('restart_step_multipliers',
        [[.25,.25],[.25,1.],[1.,.25],[.25,4.],[4.,.25],[.0625,.0625]])]
    remaining_retries = list(retry_pairs)
    history, restarts, recenterings, boxes = [], [], [], []
    snapshots = {}
    certificate = initial_certificate = None
    domain = box = z = cache = windows = None
    k = 0
    candidate = best_candidate = None
    status, stop_reason, error = 'completed', 'budget', None
    pending = None
    accounting = dict(initialization_calls=0, operator_calls=0,
                      recenter_calls=0, restart_calls=0)

    def reset_windows():
        return StallWindows(oracle.envelope_calls,
            wc.get('stall_window_queries', 1000),
            wc.get('stall_nonimproving_windows', 2),
            wc.get('stall_min_relative_improvement', .01))

    def valid_box(b):
        if b['cap_active'] or not b['domain_certified'] or not b['original_builder_representable']:
            raise ValueError('Original sufficient domain unavailable; numerical guard activated')

    def snapshot(name, snapshot_status='completed'):
        if z is None or domain is None:
            return None
        path = snapshot_dir / (name + '.json')
        npz = snapshot_dir / (name + '.npz')
        arrays = dict(center=center, c=oracle.c,
                      q_lower=domain.q_lower, q_upper=domain.q_upper)
        for label, point in [('point', z), ('cache', cache),
                             ('pending_operator', None if pending is None else pending.get('f'))]:
            if point is not None:
                arrays.update({label+'_'+block: value for block, value in
                               zip(('y','q','mu','lam'), point.blocks())})
        if pending is not None and pending.get('m') is not None:
            arrays['pending_m'] = pending['m']
        temporary = npz.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, **arrays)
        temporary.replace(npz)
        metadata = dict(name=name, center=center.tolist(), certificate=certificate,
            c=oracle.c.tolist(), source_calls=oracle.envelope_calls,
            training_calls=oracle.envelope_calls, iteration=k,
            target_reached=bool(certificate <= cfg.center_tolerance),
            status=snapshot_status, domain=asdict(domain), box=box,
            domain_validation=check_domain(mdp, center, certificate, cfg.xi),
            domain_valid=bool(box['domain_certified'] and not box['cap_active']),
            state_file=str(npz.resolve()), has_cache=cache is not None,
            pending_action=None if pending is None else pending['action'],
            pending_candidate=None if pending is None else pending.get('candidate'),
            controller=controller, steps=dict(eta=eta,beta=beta),
            active_step_multiplier=list(active_pair),
            remaining_retries=[list(p) for p in remaining_retries],
            stall_windows=None if windows is None else vars(windows),
            counters=dict(operator_calls=oracle.calls, envelope_calls=oracle.envelope_calls),
            cost_breakdown=dict(accounting), accepted_recenterings=len(recenterings),
            recenterings=list(recenterings), restarts=list(restarts),
            best_candidate_certificate=best_candidate,
            config=asdict(cfg), checks_passed=bool(
                domain_contains_relative(domain,z) and box['domain_certified'] and not box['cap_active']))
        write(path, metadata)
        snapshots[name] = str(path.resolve())
        return metadata

    def record(event='progress', value=None):
        row = dict(event=event, iteration=k, training_calls=oracle.envelope_calls,
            training_envelope_calls=oracle.envelope_calls,
            center_certificate=certificate, candidate_certificate=value,
            best_candidate_certificate=best_candidate,
            accepted_recenterings=len(recenterings), restart_count=len(restarts),
            eta=eta, beta=beta, elapsed_seconds=time.monotonic()-begin)
        if z is not None and domain is not None:
            row.update(y_at_lower=int(np.count_nonzero(np.isclose(np.log(z.y),np.log(domain.y_lower),rtol=0,atol=1e-9))),
                y_at_upper=int(np.count_nonzero(np.isclose(np.log(z.y),np.log(domain.y_upper),rtol=0,atol=1e-9))))
        history.append(row)
        try:
            job.progress(stage='warm', **{key:value for key,value in row.items() if key != 'elapsed_seconds'})
        except Deadline:
            if event != 'terminal':
                raise

    def boundary_before(count):
        """Record the exact short-prefix state before an atomic operation."""
        if 'short' not in snapshots and oracle.envelope_calls + count > short_budget:
            snapshot('short')
        oracle.require(count)

    def fresh_state(new_center, new_certificate):
        old_center = oracle.center.copy()
        oracle.center = new_center.copy()
        try:
            new_domain, new_box = capped_domain(oracle,new_certificate,INACTIVE_GUARDS,cfg.xi,cfg.rho)
            valid_box(new_box)
            m1,_ = oracle.envelope(np.ones(mdp.n_states))
            p = new_domain.project(Point(np.ones(mdp.n_states),m1,
                np.zeros(mdp.n_states),np.zeros_like(mdp.reward)))
            p = new_domain.project(reset_with_diagnostics(oracle,p,new_domain,job))
            if not all(np.all(np.isfinite(a)) for a in p.blocks()):
                raise FloatingPointError('Nonfinite reset state')
            return new_domain,new_box,p
        except Exception:
            oracle.center = old_center
            raise

    def retry(reason):
        nonlocal eta,beta,active_pair,z,cache,domain,box,windows,pending,stop_reason
        if not remaining_retries:
            stop_reason = 'restart_list_exhausted'
            return False
        pending = dict(action='restart', reason=reason)
        boundary_before(3)
        calls = oracle.envelope_calls
        pair = remaining_retries.pop(0)
        try:
            new_domain,new_box,new_z = fresh_state(center,certificate)
        finally:
            accounting['restart_calls'] += oracle.envelope_calls-calls
        domain,box,z = new_domain,new_box,new_z
        active_pair = pair
        eta,beta = cfg.eta*pair[0],cfg.beta*pair[1]
        cache = None
        windows = reset_windows()
        pending = None
        restarts.append(dict(reason=reason, source_calls=oracle.envelope_calls,
            before_calls=calls, reset_calls=oracle.envelope_calls-calls,
            center_certificate=certificate, eta=eta,beta=beta,
            multiplier=list(pair), iteration=k))
        record('restart')
        snapshot('restart_%03d' % len(restarts))
        return True

    try:
        job.check_deadline()
        with np.errstate(over='raise',invalid='raise',divide='raise',under='ignore'):
            try:
                m1,_ = oracle.envelope(np.ones(mdp.n_states))
                certificate = float(mdp.alpha*np.max(np.abs(np.log(aggregate(mdp.prior,m1))))/(1-mdp.gamma))
                initial_certificate = best_candidate = certificate
                domain,box = capped_domain(oracle,certificate,INACTIVE_GUARDS,cfg.xi,cfg.rho)
                valid_box(box)
                z = domain.project(reset_with_diagnostics(oracle,Point(np.ones(mdp.n_states),m1.copy(),
                    np.zeros(mdp.n_states),np.zeros_like(mdp.reward)),domain,job))
            finally:
                accounting['initialization_calls'] = oracle.envelope_calls
            if not all(np.all(np.isfinite(a)) for a in z.blocks()):
                raise FloatingPointError('Nonfinite initial reset state')
            windows = reset_windows()
            boxes.append(dict(source_calls=oracle.envelope_calls,**box))
            snapshot('original')
            if certificate/mdp.alpha <= 1:
                snapshot('intermediate')
            record('initialization',certificate)
            while True:
                job.check_deadline()
                if certificate <= cfg.center_tolerance:
                    stop_reason = 'target'
                    break
                boundary_before(1)
                calls = oracle.envelope_calls
                try:
                    f,m = oracle(z)
                    candidate = float(mdp.alpha*np.max(np.abs(np.log(z.y)-np.log(aggregate(mdp.prior,m))))/(1-mdp.gamma))
                    if not np.isfinite(candidate) or not all(np.all(np.isfinite(a)) for a in f.blocks()):
                        raise FloatingPointError('Nonfinite warm operator')
                except (FloatingPointError,OverflowError,ValueError,np.linalg.LinAlgError) as exc:
                    accounting['operator_calls'] += oracle.envelope_calls-calls
                    record('nonfinite_operator')
                    if controller == 'restart' and retry(str(exc)):
                        continue
                    if controller == 'restart' and stop_reason == 'restart_list_exhausted':
                        break
                    raise
                accounting['operator_calls'] += oracle.envelope_calls-calls
                best_candidate = min(best_candidate,candidate)
                accept = certificate > cfg.center_tolerance and candidate <= cfg.acceptance*certificate
                stall = windows.observe(oracle.envelope_calls,candidate)
                if k % cfg.log_every == 0 or accept:
                    record('candidate',candidate)
                if certificate <= cfg.center_tolerance:
                    stop_reason = 'target'
                    break
                if accept:
                    pending = dict(action='recenter',f=f,m=m,candidate=candidate)
                    boundary_before(3)
                    new_center = center + mdp.alpha*np.log(z.y)
                    calls = oracle.envelope_calls
                    try:
                        new_domain,new_box,new_z = fresh_state(new_center,candidate)
                    finally:
                        accounting['recenter_calls'] += oracle.envelope_calls-calls
                    before = certificate
                    center,certificate,domain,box,z = new_center,candidate,new_domain,new_box,new_z
                    cache = None
                    pending = None
                    remaining_retries = [p for p in retry_pairs if p != active_pair]
                    windows = reset_windows()
                    recenterings.append(dict(iteration=k,source_calls=oracle.envelope_calls,
                        training_envelope_calls=oracle.envelope_calls,old_certificate=before,
                        new_certificate=certificate,contraction_bound=cfg.acceptance*before,
                        center=center.tolist(),eta=eta,beta=beta))
                    boxes.append(dict(source_calls=oracle.envelope_calls,**box))
                    record('recenter',candidate)
                    snapshot('accepted_%03d' % len(recenterings))
                    if 'intermediate' not in snapshots and certificate/mdp.alpha <= 1:
                        snapshot('intermediate')
                else:
                    if controller == 'restart' and stall:
                        pending = dict(action='restart',f=f,m=m,candidate=candidate)
                        if not retry('stall'):
                            break
                        continue
                    try:
                        direction = f if cache is None else f.scaled(2).plus(cache,-1)
                        new_z = prox(z,direction,domain,eta,beta)
                        if not all(np.all(np.isfinite(a)) for a in new_z.blocks()):
                            raise FloatingPointError('Nonfinite warm prox update')
                    except (FloatingPointError,OverflowError,ValueError,np.linalg.LinAlgError) as exc:
                        record('nonfinite_update',candidate)
                        if controller == 'restart' and retry(str(exc)):
                            continue
                        if controller == 'restart' and stop_reason == 'restart_list_exhausted':
                            break
                        raise
                    z,cache = new_z,f
                    k += 1
    except EnvelopeBudgetExhausted:
        stop_reason = 'budget'
    except Deadline:
        status,stop_reason = 'deadline_censored','deadline'
    except (FloatingPointError,OverflowError,ValueError,np.linalg.LinAlgError) as exc:
        status,stop_reason = 'numerical_stop','numerical_failure'
        error = dict(type=type(exc).__name__,message=str(exc))
    checks = bool(z is not None and domain is not None and box is not None and
        box['domain_certified'] and not box['cap_active'] and
        domain_contains_relative(domain,z) and oracle.envelope_calls <= budget and
        sum(accounting.values()) == oracle.envelope_calls and
        all(r['new_certificate'] <= r['contraction_bound']+1e-12 for r in recenterings))
    if status == 'numerical_stop':
        checks = False
    if z is not None:
        if 'short' not in snapshots:
            snapshot('short',status)
        snapshot('terminal',status)
    record('terminal')
    return dict(status=status,stop_reason=stop_reason,numerical_stop=error,
        controller=controller,checks_passed=checks,training_calls=oracle.envelope_calls,
        training_envelope_calls=oracle.envelope_calls,source_calls=oracle.envelope_calls,
        budget=budget,unused_budget=budget-oracle.envelope_calls,
        certificate=certificate,initial_certificate=initial_certificate,
        target_reached=bool(certificate is not None and certificate<=cfg.center_tolerance),
        target=cfg.center_tolerance,center=center.tolist(),c=oracle.c.tolist(),
        history=history,restarts=restarts,recenterings=recenterings,
        snapshots=snapshots,box_history=boxes,last_box=box,iterations=k,
        counters=dict(operator_calls=oracle.calls,envelope_calls=oracle.envelope_calls),
        cost_breakdown=accounting,wall_seconds=time.monotonic()-begin,
        config=asdict(cfg),best_candidate_certificate=best_candidate)
