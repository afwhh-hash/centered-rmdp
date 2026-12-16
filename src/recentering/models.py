"""Paired Garnets and a separately labelled temperature-floor supplement.

The ordinary study retains independent Uniform[0, 1) rewards.  The supplement
uses the sampled study's balanced low/high transition construction and inverse
Bellman rewards.  Its supplied inexact center is part of the construction, not
an initialization available for a general unknown Garnet.  All subsequent
center certificates are computed by the usual Bellman-residual calculation.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp, xlogy

from rmdp.comparison import initial_center
from rmdp.environments import TabularMDP, make_frozen_lake
from rmdp.garnet_scaling import make_model as make_random_garnet
from rmdp.kl import solve_kl_rows
from rmdp.machine_replacement import make_machine_replacement
from rmdp.portfolio import make_robust_portfolio


FLOOR_FAMILIES = ('temperature_floor_garnet', 'garnet_floor', 'garnet_temperature_floor')
APPLICATION_FAMILIES = ('machine_replacement', 'portfolio', 'frozen_lake')
SUPPLIED_OFFSET = .12
SUPPLIED_JITTER = .001
TEMPERATURE_FLOOR = 1.


def _rng(seed, states, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, states, stream]))


def _binary_kl(q):
    """KL(Bernoulli(q) || Bernoulli(1/2)), with endpoint conventions."""
    return float(xlogy(q, 2*q) + xlogy(1-q, 2*(1-q)))


def _structured_values(states, seed):
    rng = _rng(seed, states, 1)
    return np.r_[rng.uniform(2.10, 2.15, states//2),
                 rng.uniform(2.75, 2.80, states-states//2)]


def _make_structured(cell, seed):
    s, a, b = (int(cell[k]) for k in ('states', 'actions', 'branching'))
    if s < 2 or a < 1 or not 2 <= b <= 2*(s//2):
        raise ValueError('Structured supports must fit two nonempty value groups')
    radius = float(cell['radius'])
    if not 0 < radius < np.log(2):
        raise ValueError('Balanced-group temperature proof requires 0 < radius < log(2)')
    low, high = np.arange(s//2), np.arange(s//2, s)
    rng = _rng(seed, s, 0)
    transition = np.zeros((s, a, s))
    for row in transition.reshape(-1, s):
        nlow = b//2 + (int(rng.integers(2)) if b % 2 else 0)
        row[rng.choice(low, nlow, replace=False)] = .5/nlow
        row[rng.choice(high, b-nlow, replace=False)] = .5/(b-nlow)
    value = _structured_values(s, seed)
    logits = _rng(seed, s, 2).uniform(-.025, .025, (s, a))
    prior = np.full((s, a), 1/a)
    alpha, gamma = float(cell['alpha']), float(cell['gamma'])
    normalizer = alpha*logsumexp(np.log(prior)+logits/alpha, axis=1)
    q = value[:, None]+logits-normalizer[:, None]
    inner = solve_kl_rows(transition.reshape(-1, s), value, radius)
    reward = q-gamma*inner.value.reshape(s, a)
    supplied = value + SUPPLIED_OFFSET + _rng(seed, s, 3).uniform(
        -SUPPLIED_JITTER, SUPPLIED_JITTER, s)
    return TabularMDP(transition, reward, gamma, alpha, radius, prior,
        name=cell['cell_id']+f'-seed{seed}', metadata={
            'family': 'temperature_floor_garnet', 'cell_id': cell['cell_id'],
            'model_seed': int(seed), 'branching': b,
            'connectivity': cell.get('connectivity', 'medium'),
            'inverse_bellman_rewards': True,
            'reward_distribution': 'constructed inverse-Bellman; not iid uniform',
            'reward_changes_with_gamma_alpha_radius': True,
            'reward_range': [float(reward.min()), float(reward.max())],
            'probability_distribution': 'half mass per value group, uniform within each selected group',
            'low_value_states': low.tolist(), 'high_value_states': high.tolist(),
            'required_temperature_floor': TEMPERATURE_FLOOR,
            'supplied_initial_center': supplied.tolist(),
            'supplied_center_offset': SUPPLIED_OFFSET,
            'supplied_center_jitter_bound': SUPPLIED_JITTER,
            'supplied_center_residual_certificate_upper_bound': (
                SUPPLIED_OFFSET + SUPPLIED_JITTER*(1+gamma)/(1-gamma)),
            'initialization_scope': ('conditional constructed-center supplement; initial center '
                'uses the generator solution plus an offset and independent jitter; '
                'ordinary residual certification and OE updates follow'),
            'generation_envelope_calls': 1,
            'generation_exact_kl_rows': s*a,
            'generation_cost_scope': 'model generation, outside solver work',
        })


def make_model(cell, seed):
    """Construct paired Garnets or the previously audited fixed application models."""
    family = cell.get('family', 'garnet')
    if family == 'garnet':
        model = make_random_garnet(cell, seed)
        model.metadata.update({
            'family': 'garnet', 'reward_distribution': 'iid Uniform[0,1)',
            'reward_pairing': 'same S, A, seed across B, gamma, alpha',
            'nominal_pairing': 'same S, A, B, seed across gamma, alpha',
            'effective_transition_ambiguity': bool(cell['branching'] > 1),
            'singleton_ambiguity_note': ('B=1 gives singleton supported KL balls' if
                cell['branching'] == 1 else None),
        })
    elif family in FLOOR_FAMILIES:
        model = _make_structured(cell, seed)
    elif family in APPLICATION_FAMILIES:
        args = {k:cell[k] for k in ('gamma', 'alpha', 'radius')}
        if family == 'machine_replacement':
            model = make_machine_replacement(n_states=cell['states'],
                reward_scale=cell['reward_scale'], **args)
        elif family == 'portfolio':
            model = make_robust_portfolio(reward_scale=cell['reward_scale'], **args)
        else:
            model = make_frozen_lake(map_name=cell.get('map','4x4'),
                is_slippery=cell.get('is_slippery',True), **args)
        model.metadata.update(family=family, calibration_scope='fixed_model_in_sample',
            model_replication='One fixed nominal model; seed is an identifier only')
    else:
        raise ValueError(f'Unsupported study family: {family}')
    if (model.n_states, model.n_actions) != (cell['states'], cell['actions']):
        raise AssertionError('Model dimensions differ from the design')
    if (family == 'garnet' or family in FLOOR_FAMILIES) and not np.all(
            (model.transition > 0).sum(axis=-1) == cell['branching']):
        raise AssertionError('Explicit Garnet support size not respected')
    return model


def initial_center_for_model(mdp):
    """Return the declared initial center; never perform a Bellman update."""
    if mdp.metadata.get('family') == 'temperature_floor_garnet':
        return np.array(mdp.metadata['supplied_initial_center'], dtype=float, copy=True)
    return initial_center(mdp)


def certify_domain(mdp, center, certificate, xi=.15):
    """Prove a positive population KL temperature floor on a frozen y box.

    The queried values range in C_j +/- (b + alpha*xi).  If every high-group
    value exceeds every low-group value by g>0 and every nominal row assigns
    half its mass to each group, exponential tilting at temperature t gives
    low-group mass at least logistic(g/t).  KL data processing therefore gives
    H(t) >= KL(Bern(logistic(g/t)) || Bern(1/2)).  If q_delta solves binary KL
    equal to the largest row radius, every row optimizer has
    t_star >= g / log(q_delta/(1-q_delta)).

    This is a uniform deterministic/population certificate, not an empirical
    sampled-model certificate.  Failure to certify is not proof of nonsmoothness.
    The certificate concerns envelope calls at y, not evaluation-only Q residual
    calls at A q, which can lie in a different value box.
    """
    applicable = mdp.metadata.get('family') == 'temperature_floor_garnet'
    result = dict(applicable=applicable, certified=False,
        temperature_floor_certified=False,
        scope='all y in the declared frozen domain; population transition law',
        population_only=True, empirical_temperature_floor_asserted=False,
        diagnostic_q_residual_domain_included=False)
    if not applicable:
        result['reason'] = 'Balanced value-group proof applies only to the constructed floor supplement'
        return result
    center = np.asarray(center, dtype=float)
    if center.shape != (mdp.n_states,) or not np.all(np.isfinite(center)):
        raise ValueError('Domain center must have one finite value per state')
    if not np.isfinite(certificate) or certificate < 0 or not np.isfinite(xi) or xi < 0:
        raise ValueError('Certificate and xi must be finite and nonnegative')
    low = np.asarray(mdp.metadata['low_value_states'], dtype=int)
    high = np.asarray(mdp.metadata['high_value_states'], dtype=int)
    partitions = np.array_equal(np.sort(np.r_[low, high]), np.arange(mdp.n_states))
    half_mass = bool(partitions and np.allclose(mdp.transition[:, :, low].sum(-1),
        .5, atol=1e-13, rtol=0) and np.allclose(mdp.transition[:, :, high].sum(-1),
        .5, atol=1e-13, rtol=0))
    half_width = float(certificate + mdp.alpha*xi)
    gap = float(center[high].min()-center[low].max()-2*half_width)
    radius = float(mdp.radius.max())
    t0 = float(mdp.metadata.get('required_temperature_floor', TEMPERATURE_FLOOR))
    valid_radius = bool(0 < float(mdp.radius.min()) <= radius < np.log(2))
    bound = 0.
    h_t0 = 0.
    q_delta = None
    if half_mass and valid_radius and gap > 0:
        q_delta = float(brentq(lambda q: _binary_kl(q)-radius, .5, 1., xtol=1e-14))
        bound = float(gap/(np.log(q_delta)-np.log1p(-q_delta)))
        h_t0 = _binary_kl(expit(gap/t0))
    certified = bool(half_mass and valid_radius and gap > 0 and bound >= t0)
    result.update(certified=certified, temperature_floor_certified=certified,
        nominal_half_mass=half_mass, valid_radius=valid_radius,
        min_group_gap=gap, actual_box_group_gap=gap, value_box_half_width=half_width,
        certificate=float(certificate), xi=float(xi), maximum_radius=radius,
        required_temperature_floor=t0, analytic_temperature_lower_bound=bound,
        optimal_temperature_lower_bound=bound, binary_radius_root=q_delta,
        H_t0_lower_bound=h_t0, H_t0_radius_margin=h_t0-radius,
        reason=('uniform positive temperature floor proved' if certified else
                'balanced-group gap bound does not prove the requested temperature floor'))
    return result


check_domain = certify_domain
