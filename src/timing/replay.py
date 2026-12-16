"""One fresh replay per seed and target. All methods use the first qualifying budget."""
from horizon import *
import multiprocessing as mp
folder=Path('timed_'+os.environ['TIMING_SESSION']);folder.mkdir(exist_ok=True)
METHODS=['Clarabel','OE','MP']
SESSION=os.environ['TIMING_SESSION']
def init(bar):
    global sync
    sync=bar
    m=model(30,4,12500)
    w=warm(m,.1);d=init_oe(m,w)
    cfg=read('frozen.json')
    if SESSION=='pd':
        for method in ('OE','MP'):compute(m,w,d,method,cfg[method],100,True,.001)
    mod=build_centered_conic(m,w[0],w[3],row_local_offsets=True)
    conic_solve(m,mod,12,w[-1])
def task(args):
    s,t,seed,order=args
    file=label(s,t,seed)+'.json'
    cl=read(Path('cl')/file);pd=read(Path('pd')/file)
    cfg=read('frozen.json')
    m=model(s,4,seed)
    assert cl['hash']==pd['hash']==fingerprint(m) and pd['cfg']==cfg
    vr,qr,refbound,_=reference(m)
    w=warm(m,t)
    c,v,q0,b,k,_,p=w
    assert b<=m.alpha*t and abs(b-cl['b'])<1e-10 and abs(b-pd['b'])<1e-10
    assert k==cl['k']==pd['k'] and sup(c,vr)<=b+5e-9 and refbound<2e-9
    eps=goals(s,t)
    assert eps==cl['eps']==pd['eps']
    hints=p.hint.copy()
    meta=dict(S=s,A=4,tau=t,seed=seed,hash=pd['hash'],center_backups=k,cert=b,actual_center=sup(c,vr),
              normalized_cert=b/m.alpha,normalized_error=sup(c,vr)/m.alpha,normalized_span=float(np.ptp(c-vr))/m.alpha,
              reference_bound=refbound,q0_error=sup(q0,qr),baseline=cl['baseline'])
    rows=[]
    assert pd['check_every_update']
    for j,method in order:
        e=eps[j]
        cap=(cl['caps'] if method=='Clarabel' else pd['caps'][method])[j]
        info=dict(**meta,method=method,target=e,cap=cap,ok=int(cap is not None))
        p.hint[:]=hints
        gc.collect()
        sync.wait(timeout=300)
        if cap is None:
            vals=([z['cert'] for z in cl['trace'] if z['cert'] is not None] if method=='Clarabel' else [z[1] for z in pd['trace'][method]])
            info.update(miss_best=min(vals+[cl['baseline']]))
            assert info['miss_best']>e
            rows.append(info)
            continue
        gc.disable()
        try:
            t0=clock()
            b0=bound(m,p,q0)
            t1=clock()
            if cap==-1:
                t2=t3=t4=t1
                q=q0;cert=b0
            else:
                if method=='Clarabel':
                    mod=build_centered_conic(m,c,b,row_local_offsets=True)
                    t2=clock()
                    sol,q=conic_solve(m,mod,cap,p)
                else:
                    dual=init_oe(m,w)
                    t2=clock()
                    q=compute(m,w,dual,method,cfg[method],cap,True,e)
                t3=clock()
                cert=bound(m,p,q)
                t4=clock()
        finally:gc.enable()
        if cap!=-1 and method=='Clarabel':
            del mod
            check=next(v for v in cl['trace'] if v['cap']==cap)
            assert sol['threads']==1 and sol['backend']==check['backend']
            assert abs(cert-check['cert'])<5e-9 and check['k']==sol['k']
            info.update(backend=sol['backend'],linear_threads=sol['threads'],nnzA=sol['nnzA'],nnzL=sol['nnzL'])
            info.update(status=sol['status'],conic_iterations=sol['k'],conic_setup_ms=sol['setup']*1000,
                        conic_solve_ms=sol['solve']*1000,conic_recovery_ms=sol['recover']*1000)
        audit=bound(m,Packed(m),q)
        actual=sup(q,qr)
        assert abs(b0-pd['baseline'])<1e-9
        assert np.isfinite(cert) and cert<=e and audit<=e and abs(audit-cert)<5e-9 and actual<=cert+5e-9 and actual<=e,(file,cap,method,cert,e,audit,actual)
        info.update(ms=(t4-t0)*1000,handoff_ms=(t1-t0)*1000,init_ms=(t2-t1)*1000,work_recovery_ms=(t3-t2)*1000,check_ms=(t4-t3)*1000,
                    certificate=cert,audit=audit,error=actual)
        rows.append(info)
    emit(folder/file,dict(order=order,settings=cfg,check_every_update=True,session=SESSION,linear_selection='auto',results=rows))
    return file
def main():
    N=max(n for n in range(1, min(WORKERS,6)+1) if len(SEEDS)%n==0)
    context=mp.get_context('spawn')
    barrier=context.Barrier(N)
    rng=random.Random(741125)
    start=clock()
    with ProcessPoolExecutor(max_workers=N,mp_context=context,initializer=init,initargs=(barrier,)) as pool:
        for s,t in cells():
            for i in range(0,len(SEEDS),N):
                order=list(product(range(len(goals(s,t))),METHODS));rng.shuffle(order)
                order=[pair for pair in order if (pair[1]=='Clarabel') == (SESSION=='cl')]
                group=[(s,t,n,order) for n in SEEDS[i:i+N]]
                if all((folder/(label(s,t,n)+'.json')).exists() for _,_,n,_ in group):continue
                print('start',s,t,i,round(clock()-start,1),flush=True)
                list(pool.map(task,group))
                print('saved',s,t,i,round(clock()-start,1),flush=True)
if __name__=='__main__':main()
