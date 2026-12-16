from study import *
CAL=Path('cal'); CAL.mkdir(exist_ok=True)
GRID2={'OE':list(product([.006,.009,.012,.014,.016,.018,.02],[.018,.026,.0325,.04,.05,.06])),
       'MP':list(product([.012,.016,.02,.024,.028,.032,.036],[.038,.052,.065,.078,.09,.11]))}
@lru_cache(maxsize=3)
def cached(s,t,seed):
    m=model(s,4,seed); w=warm(m,t)
    dual=init_oe(m,w)
    return m,w,dual
def run(job):
    method,eta,prod,s,t,seed,bud=job
    path=CAL/(calid(method,eta,prod)+'_'+label(s,t,seed)+f'_{bud}.json')
    if path.exists():return read(path)
    m,w,d=cached(s,t,seed)
    rec,_=iterate(m,w,d,method,eta,prod/eta,bud)
    info=[]
    for h in range(5):
        seq=rec[h::5];err=seq[:,2];best=float(err.min())
        hits=[]
        for eps in EPS:
            hit=np.flatnonzero(err<=eps)
            hits.append(int(seq[hit[0],0]) if hit.size else None)
        info.append(dict(mode=h,hits=hits,best=best,final=float(err[-1])))
    result=dict(method=method,eta=eta,prod=prod,beta=prod/eta,s=s,t=t,seed=seed,bud=bud,data=info)
    emit(path,result);return result
def measure(row,h,idx):
    d=row['data'][h];hit=d['hits'][idx]
    return math.log(hit if hit else row['bud']*(1+math.log10(d['best']/EPS[idx])))
def screen(pool,method):
    jobs=[(method,a,b,400,.1,seed,2000) for a,b in GRID2[method] for seed in DEV[:3]]
    data=list(pool.map(run,jobs));scores=[]
    for a,b in GRID2[method]:
        sub=[r for r in data if r['eta']==a and r['prod']==b]
        scores.append((min((np.mean([measure(r,h,i) for r in sub for i in [0,2,4,6]]),h) for h in range(5)),a,b))
    ranks=[(a,b) for _,a,b in sorted(scores)]
    # Retain two best from each range of primal scales for robustness testing.
    lo,hi=(.012,.016) if method=='OE' else (.02,.028)
    final=ranks[:6]
    for part in [[z for z in ranks if z[0]<lo],[z for z in ranks if lo<=z[0]<hi],[z for z in ranks if z[0]>=hi]]:
        for z in part[:2]:
            if z not in final:final.append(z)
    for z in ([(.016,.026),(.012,.0325)] if method=='OE' else [(.032,.065),(.024,.065)]):
        if z not in final:final.append(z)
    print(method,final,flush=True)
    return final
def main():
    t0=clock()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        selected={m:screen(pool,m) for m in ['OE','MP']}
        emit(Path('shortlist.json'),selected)
        print('screen',clock()-t0,flush=True)
        for s,t,n,bud in [(400,.1,6,7000),(400,1.,3,3800),(400,.5,3,3000),(400,.02,3,1500),(800,.1,3,3000),(100,.1,3,2500)]:
            jobs=[(m,a,b,s,t,seed,bud) for m in ['OE','MP'] for a,b in selected[m] for seed in DEV[:n]]
            list(pool.map(run,jobs))
            print('refined',s,t,clock()-t0,flush=True)
if __name__=='__main__':main()
