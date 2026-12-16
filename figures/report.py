"""Generate every numerical exhibit from case-level records."""
from collections import defaultdict
from statistics import median
import subprocess
import sys
import numpy as np
from experiments.common import ROOT, RESULTS, CONFIG, read, rows, save, write
from . import panels


def quartiles(values):
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return dict(q25=q1, median=med, q75=q3)


def recentering(source, out):
    points = rows(source/'refinement_points.csv')
    history = defaultdict(list)
    for r in rows(source/'workload.csv'):
        history[r['job_id']].append((int(r['work']), float(r['error'])))
    assert len(history) == len(points) == 378
    groups = defaultdict(list)
    settings = defaultdict(set)
    for p in points:
        for k in ('initial_q','final_q','initial_policy','final_policy'):
            p[k] = float(p[k])
        key = p['job_id']
        assert history[key][-1] == (int(p['total_work']),p['final_q'])
        assert 51999 <= int(p['total_work']) <= 52000
        groups[p['method'],p['level']].append(p)
        settings[p['family']].add(key.split('--evaluation-')[0])
    design = read(CONFIG/'recentering.json')['cells']
    table = []
    for family in dict.fromkeys(c['family'] for c in design):
        cells = [c for c in design if c['family']==family]
        counts = sum(len(c['evaluation_seeds']) for c in cells)
        assert counts==len(settings[family])
        row = dict(environment=family)
        for key in ('states','actions','branching','gamma','alpha','radius'):
            values=sorted({c[key] for c in cells if c[key] is not None})
            row[key]=', '.join(map(str,values)) or '--'
        table.append(dict(**row,cases=counts))
    write(out/'environments.csv',table)
    labels = ['Garnet','Machine replacement','Synthetic portfolio','Frozen Lake']
    tex = [r'\begin{tabular}{lcccllr}',r'\hline',
           r'Environment & $S$ & $A$ & $B$ & $\gamma$ & $\alpha$ & Cases \\', r'\hline']
    for label, line in zip(labels,table):
        values = [str(line[k]) for k in ('states','actions','branching','gamma','alpha','cases')]
        tex.append(' & '.join([label]+values)+r' \\')
    (out/'environments.tex').write_text('\n'.join(tex+[r'\hline',r'\end{tabular}','']))
    curves, summary = [], []
    grid = np.linspace(0,52000,151)
    for (method,level), group in sorted(groups.items()):
        assert len(group)==63
        by_family = defaultdict(list)
        for p in group:
            costs, errors = map(np.array,zip(*history[p['job_id']]))
            assert (np.diff(costs)>=0).all()
            last = np.searchsorted(costs,grid,side='right')-1
            by_family[p['family']].append((last>=0) & (errors[last]<=.001))
        assert sorted(map(len,by_family.values())) == [6,6,6,45]
        fractions = np.mean([np.mean(samples,axis=0) for samples in by_family.values()],axis=0)
        curves.extend(dict(method=method, level=level, output='average', weighting='equal_family',
                           allowance=cost, fraction=rate, planned=63) for cost,rate in zip(grid,fractions))
        summary.append(dict(method=method,level=level,success_equal_family=fractions[-1],
                 initial_q_hits=sum(p['initial_q']<=.001 for p in group),
                 q_hits=sum(p['final_q']<=.001 for p in group),
                 q_improved=sum(p['final_q']<p['initial_q'] for p in group),
                 policy_hits=sum(p['final_policy']<=.001 for p in group),
                 median_q=median(p['final_q'] for p in group),
                 median_policy_loss=median(p['final_policy'] for p in group)))
    write(out/'warm_start_curves.csv', curves)
    write(out/'warm_start_summary.csv',summary)
    panels.warm(out/'figures',points,curves)
    panels.policy(out/'figures',points)


def spread(path,out):
    records = rows(path)
    assert len(records)==len({(r['seed'],r['d_over_alpha']) for r in records})==180
    for seed in range(7310,7340):
        group = [r for r in records if int(r['seed'])==seed]
        assert len(group)==6 and len({r['transition_sha256'] for r in group})==1
    summary = []
    for gap in [0,4,8,16,24,32,'pooled']:
        group = [r for r in records if gap=='pooled' or int(r['d_over_alpha'])==gap]
        item = dict(spread=gap, n=len(group), strict_centers=sum(r['phase_one_hit']=='True' for r in group),
                    max_relative_bound=max(float(r['phase_one_certificate'])/.5 for r in group))
        for arm in ('midpoint','global_offset','row_local','oe','mp'):
            valid = [r for r in group if r.get(arm+'_budget_ok','True')=='True' and r[arm+'_e_Q']]
            errors = [float(r[arm+'_e_Q']) for r in valid if np.isfinite(float(r[arm+'_e_Q']))]
            item[arm+'_median_q'] = median(errors) if errors else None
            item[arm+'_finite'] = len(errors)
            item[arm+'_certified'] = sum(bool(r[arm+'_q_bound']) and float(r[arm+'_q_bound'])<=.001 for r in valid)
        for k in ('phase_one_calls','rvi_warm','oe_calls','mp_calls','rvi_from_oe','rvi_refine'):
            values=[int(r[k]) for r in group if r[k] and (k not in ('oe_calls','mp_calls') or
                     (r.get(k[:2]+'_budget_ok','True')=='True' and r[k[:2]+'_q_bound']
                      and float(r[k[:2]+'_q_bound'])<=.001))]
            item[k] = median(values) if values else None
        summary.append(item)
    write(out/'value_spread_summary.csv',summary)
    arms = (('midpoint', 'Clarabel, fixed midpoint'), ('global_offset', 'Clarabel, global offset'),
            ('row_local', 'Clarabel, local offset'), ('oe','OE after Phase I'), ('mp','MP after Phase I'))
    labels = [str(x['spread']) for x in summary[:-1]]
    lines = [r'\begin{tabular}{lrrrrrr}', r'\hline',
             'Configuration, $d/\\alpha$ & ' + ' & '.join(labels) + r' \\', r'\hline']
    for key,label in arms:
        counts = [str(x[key+'_certified']) for x in summary[:-1]]
        lines.append(label + ' & ' + ' & '.join(counts) + r' \\')
    (out/'value_spread_counts.tex').write_text('\n'.join(lines+[r'\hline',r'\end{tabular}','']))
    def number(x):
        if x is None:
            return '---'
        if x < .001:
            a,b = f'{x:.1e}'.split('e')
            return r'$'+a+r'\times 10^{'+str(int(b))+'}$'
        return f'{x:.3g}'
    lines=[r'\begin{tabular}{rcccccccc}', r'\hline',
           r'&\multicolumn{3}{c}{Clarabel $e_Q$}&\multicolumn{2}{c}{Warm start}&\multicolumn{3}{c}{Refinement}\\',
           r'$d/\alpha$ & Fixed & Global & Local & OE & RVI & OE & MP & RVI \\',
           r'\hline']
    for row in summary[:-1]:
        fields=[str(row['spread'])]+[number(row[k+'_median_q']) for k in ('midpoint','global_offset','row_local')]
        fields += [f'{row[k]:g}' if row[k] is not None else '---'
                   for k in ('phase_one_calls','rvi_warm','oe_calls','mp_calls','rvi_from_oe')]
        lines.append(' & '.join(fields)+r' \\')
    (out/'value_spread.tex').write_text('\n'.join(lines+[r'\hline',r'\end{tabular}','']))


def timing(path,out):
    groups=defaultdict(list)
    centers=defaultdict(list)
    records=rows(path)
    for r in records:
        s,t,e = int(r['S']), float(r['tau']), float(r['target'])
        groups[s,t,e,r['method']].append(r)
        if int(r['ok']):
            assert max(float(r[x]) for x in ('error','certificate','audit'))<=e
        if s==400 and e==.001 and r['method']=='Clarabel':
            centers[t].append(float(r['center_backups']))
    assert len(groups)==51
    summary=[]
    for (s,t,e,m), group in sorted(groups.items()):
        assert len(group)==len(set(r['seed'] for r in group))==30
        hits=[r for r in group if int(r['ok'])]
        entry=dict(S=s,A=4,SA=4*s,tau=t,epsilon=e,method=m,hits=len(hits),attempts=30)
        for field in ('ms','cap','certificate','error'):
            for q,v in quartiles([float(r[field]) for r in hits]).items():
                entry[q+'_'+field]=v
        summary.append(entry)
    write(out/'Garnet_summary.csv',summary)
    write(out/'Garnet_centers.csv', (dict(tau=k,median_backups=median(v)) for k,v in sorted(centers.items())))
    subprocess.run([sys.executable, ROOT/'src/timing/plot.py'], cwd=out, check=True)


def sampled(garnet, crew, out):
    gdata, mdata, initial = [], [], {}
    if garnet:
        data=rows(garnet)
        for b in (3,6,15):
            base=[r for r in data if int(r['branching'])==b]
            initial[b]=[median(float(r[k]) for r in base) for k in ('initial_q','initial_policy')]
            for n in panels.BUDGETS:
                block=[r for r in base if int(r['budget'])==n]
                assert len(block)==75 and len({r['prefix'] for r in block})==25
                for m,*_ in panels.METHODS.values():
                    sub=[r for r in block if r['method']==m]
                    assert len({(r['model'],r['stream']) for r in sub})==25
                    for metric in ('q_error','policy_loss'):
                        gdata.append(dict(branching=b,method=m,metric=metric,budget_per_row=n,
                            n=25,independent_models=5,**quartiles([float(r[metric]) for r in sub])))
        write(out/'sampled_curves.csv',gdata)
        panels.connectivity(out/'figures',gdata,initial)
    pilot=None
    if crew:
        data=rows(crew)
        start={float(r['q_error']) for r in data if r['budget']=='0'}
        assert max(start)-min(start)<1e-10
        pilot=min(start)
        for n in panels.BUDGETS:
            block=[r for r in data if int(r['budget'])==n]
            assert len(block)==36 and len({r['sample_hash'] for r in block})==12
            for m in panels.METHODS:
                sub=[r for r in block if r['method']==m]
                assert len({r['seed'] for r in sub})==12 and all(int(r['consumed'])==n for r in sub)
                mdata.append(dict(method=m,transitions_per_pair=n,test_streams=12,
                                  **quartiles([float(r['q_error']) for r in sub])))
        write(out/'maintenance_summary.csv',mdata)
        ref=read(crew.parent/'reference.json')
        save(out/'crew_constraint.json',dict(binding_states=len(ref['binding_states']),
              unconstrained_replacement=ref['unconstrained_policy'][-1][-1],
              constrained_replacement=ref['reference_policy'][-1][-1],pilot_q_error=pilot))
    panels.sampled(out/'figures',gdata,mdata,initial.get(6,[None])[0],pilot)


def render(out, sources=None):
    if sources is None:
        sources={k:RESULTS for k in ('recentering','value_spread','timing','sampled_garnet','maintenance')}
    (out/'figures').mkdir(parents=True,exist_ok=True)
    def data(name,archived,fresh):
        base=sources.get(name)
        return base/(archived if base==RESULTS else fresh) if base else None
    if 'recentering' in sources:
        recentering(sources['recentering'],out)
    if 'value_spread' in sources:
        spread(data('value_spread','value_spread.csv','mixed_successor_cases.csv'),out)
    if 'timing' in sources:
        timing(data('timing','timing.csv','Garnet_cases.csv'),out)
    if 'sampled_garnet' in sources or 'maintenance' in sources:
        sampled(data('sampled_garnet','sampled_garnet.csv','sampled_garnet.csv'),
                data('maintenance','maintenance.csv','measurements.csv'),out)
