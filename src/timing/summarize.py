"""Audit the measured records. All main statistics use unique model-level hits."""
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import csv,json,sys
def write(p,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with open(p,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
def read(p):return json.loads(Path(p).read_text())
def stats(xs):
    if not xs:return None,None,None
    return tuple(np.percentile(xs,[25,50,75],method='linear'))
def quantiles(x,name):
    return dict(zip(['q25_'+name,'median_'+name,'q75_'+name],stats(x)))
sizes=[30,100,200,400,800,1600]
levels=[1.,.5,.2,.1,.05,.02]
eps=[.01,.003,.001,.0003,.0001,.00003,.00001]
methods=['Clarabel','OE','MP']
def cells():return [(s,.1) for s in sizes]+[(400,t) for t in levels if t!=.1]
def main():
    grouped=defaultdict(list); centers=defaultdict(list);cases=[];hashes=defaultdict(set)
    config=read('frozen.json')
    for s,t in cells():
        targets=eps if s==400 and t==.1 else [.001]
        for seed in range(12601,12631):
            file=f'{s}_{t:g}_{seed}.json'
            pd=read(Path('pd')/file)
            cl=read(Path('cl')/file)
            timed=read(Path('timed')/file)
            assert pd['check_every_update'] and timed['check_every_update']
            for name,step in [('OE',1),('MP',2)]:
                trace=pd['trace'][name]
                assert all(k==i*step for i,(k,_) in enumerate(trace,1))
                assert trace[-1][0]==32000 or trace[-1][1]<=targets[-1]
            assert pd['cfg']==config==timed['settings']
            assert cl['hash']==pd['hash']
            assert cl['k']==pd['k'] and cl['b']==pd['b']<=.5*t
            assert pd['eps']==cl['eps']==targets
            hashes[s,seed].add(pd['hash'])
            assert sorted((r['method'],r['target']) for r in timed['results'])==sorted((m,e) for m in methods for e in targets)
            for x in timed['results']:
                m=x['method'];e=x['target']
                assert x['hash']==pd['hash'] and x['cert']==pd['b']
                if m=='Clarabel':
                    trace=[(v['cap'],v['cert']) for v in cl['trace'] if v['cert'] is not None]
                else:
                    trace=pd['trace'][m]
                first=next((int(k) for k,v in [(-1,cl['baseline'])]+trace if v<=e),None)
                assert first==x['cap'] and bool(x['ok'])==(first is not None)
                if x['ok']:
                    assert max(x['certificate'],x['audit'],x['error'])<=e and x['reference_bound']<2e-9
                    assert abs(x['ms']-sum(x[k] for k in ('handoff_ms','init_ms','work_recovery_ms','check_ms')))<1e-5
                cases.append(x);grouped[s,t,e,m].append(x)
                if s==400 and m=='Clarabel' and e==.001:centers[t].append(x)
    assert len(cases)==1530 and len(hashes)==180 and all(len(v)==1 for v in hashes.values())
    write('Garnet_cases.csv',cases)
    summary=[]
    for (s,t,e,m),obs in grouped.items():
        assert len(obs)==30
        hits=[r for r in obs if r['ok']]
        cl={r['seed']:r['ms'] for r in grouped[s,t,e,'Clarabel'] if r['ok']}
        pairs=[(cl[r['seed']],r['ms']) for r in hits if r['seed'] in cl]
        d=dict(S=s,A=4,SA=4*s,tau=t,epsilon=e,method=m,hits=len(hits),attempts=30)
        for k in ['ms','cap','certificate','error','init_ms','work_recovery_ms']:
            d.update(quantiles([r[k] for r in hits],k))
        d.update(paired_with_Clarabel=len(pairs),faster_than_Clarabel=sum(a>b for a,b in pairs),
                 median_paired_Clarabel_over_method=np.median([a/b for a,b in pairs]) if pairs else None)
        summary.append(d)
    summary.sort(key=lambda x:(x['S'],-x['tau'],-x['epsilon'],methods.index(x['method'])))
    write('Garnet_summary.csv',summary)
    cd=[]
    for t in levels:
        d=dict(tau=t)
        for k in ['center_backups','normalized_cert','normalized_error','normalized_span','q0_error','baseline']:
            d.update(quantiles([x[k] for x in centers[t]],k))
        cd.append(d)
    write('Garnet_centers.csv',cd)
    print(len(cases),'unique outcomes',sum(r['ok'] for r in cases),'certified',max(r['reference_bound'] for r in cases),'reference bound')
    print('misses',Counter((r['method'],r['S'],r['tau'],r['target']) for r in cases if not r['ok']))
    for s,t in cells():
        for e in (eps if s==400 and t==.1 else [.001]):
            txt=[]
            for m in methods:
                a=grouped[s,t,e,m]; v=[r['ms'] for r in a if r['ok']]
                txt.append(f'{m} {len(v)}/30 {np.median(v):.1f}' if v else f'{m} 0/30')
            print(s,t,e,' '.join(txt))
if __name__=='__main__':main()
