"""Find budgets for both primal-dual methods without timing discovery."""
from horizon import *
folder=Path('pd');folder.mkdir(exist_ok=True)
def task(args):
    s,t,seed=args
    cfg=read('frozen.json')
    out=folder/(label(*args)+'.json')
    if out.exists():
        r=read(out)
        assert r['cfg']==cfg and r['check_every_update']
        return r['caps']
    m=model(s,4,seed)
    w=warm(m,t)
    c,v,q0,b,k,_,p=w
    hints=p.hint.copy()
    eps=goals(s,t)
    base=bound(m,p,q0)
    d=dict(check_every_update=True,S=s,tau=t,seed=seed,hash=fingerprint(m),b=b,k=k,baseline=base,eps=eps,cfg=cfg,caps={},trace={})
    for method in ['OE','MP']:
        p.hint[:]=hints
        bound(m,p,q0)
        dual=init_oe(m,w)
        rec=compute(m,w,dual,method,cfg[method],LIMIT,False,eps[-1])
        step=2 if method=='MP' else 1
        assert np.array_equal(rec[:,0],np.arange(step,step*(len(rec)+1),step))
        d['trace'][method]=rec[:,[0,2]].tolist()
        caps=[]
        for e in eps:
            ix=np.flatnonzero(rec[:,2]<=e)
            caps.append(-1 if base<=e else int(rec[ix[0],0]) if ix.size else None)
        d['caps'][method]=caps
    emit(out,d);return d['caps']
def main():
    joblist=sorted([(s,t,n) for s,t in cells() for n in SEEDS],key=lambda x:-x[0])
    start=clock()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        fs={pool.submit(task,j):j for j in joblist}
        for i,k in enumerate(as_completed(fs)):
            print(i+1,round(clock()-start,1),*fs[k],k.result(),flush=True)
if __name__=='__main__':main()
