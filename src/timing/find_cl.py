"""Clarabel discovery only. Independent timing follows in replay.py."""
from study import *
folder=Path('cl');folder.mkdir(exist_ok=True)
def task(args):
    s,t,seed=args
    out=folder/(label(*args)+'.json')
    if out.exists():return read(out)['caps']
    m=model(s,4,seed)
    c,v,q0,b,k,_,p=warm(m,t)
    base=bound(m,p,q0)
    mod=build_centered_conic(m,c,b,row_local_offsets=True)
    eps=goals(s,t)
    caps=[-1 if base<=e else None for e in eps];trace=[]
    for j in range(10,101):
        if caps[-1] is not None:break
        info,q=conic_solve(m,mod,j,p,1e-8)
        cert=bound(m,p,q) if q is not None else None
        if cert is not None and not np.isfinite(cert):cert=None
        trace.append(dict(cap=j,k=info['k'],status=info['status'],cert=cert,backend=info['backend'],threads=info['threads'],nnzA=info['nnzA'],nnzL=info['nnzL']))
        if cert is not None:
            for i,e in enumerate(eps):
                if caps[i] is None and cert<=e:caps[i]=j
        if info['k']<j or info['status']=='Solved':break
    emit(out,dict(S=s,tau=t,seed=seed,hash=fingerprint(m),b=b,k=k,baseline=base,eps=eps,caps=caps,trace=trace))
    return caps
def main():
    joblist=[(s,t,n) for s,t in [(1600,.1),(800,.1),(400,.1),(400,1.),(400,.5),(400,.2),(400,.05),(400,.02),(200,.1),(100,.1),(30,.1)] if s in SIZES for n in SEEDS]
    start=clock()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        fs={pool.submit(task,j):j for j in joblist}
        for i,k in enumerate(as_completed(fs)):
            print(i+1,round(clock()-start,1),*fs[k],k.result(),flush=True)
if __name__=='__main__':main()
