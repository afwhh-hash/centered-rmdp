from study import *
hso=here/'horizon_native.so'
if not hso.exists() or hso.stat().st_mtime<max((here/f).stat().st_mtime for f in ('kernel.cpp','horizon.cpp')):
    subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-fPIC','-fno-math-errno',
                    '-dynamiclib' if sys.platform=='darwin' else '-shared', str(here/'horizon.cpp'),'-o',str(hso)],check=True)
hlib=ctypes.CDLL(str(hso))
hlib.horizon.argtypes=[I,I,P,P,P,D,D,D,P,P,P,P,D,D,D,I,I,I,I,I,D,P,P]
hlib.horizon.restype=I
LIMIT=32000
def compute(m,w,dual,method,cfg,calls,timed,target):
    s,a=m.reward.shape
    c,v,q,b,k,tw,p=w
    # One checkpoint per completed update, counted in operator calls.
    period=2 if method=="MP" else 1
    assert calls>0 and calls%period==0
    rec=np.empty((1 if timed else calls//period,4))
    out=np.full((1 if timed else 4,s,a),np.nan)
    count=hlib.horizon(s,a,p.ip,p.pp,ptr(m.reward),m.gamma,m.alpha,RADIUS,ptr(c),ptr(q),ptr(dual),
           p.hp,b,cfg['eta'],cfg['beta'],calls,int(method=='MP'),cfg['mode'],period,int(timed),target,ptr(rec),ptr(out))
    if count<1 or (not timed and not np.isfinite(rec[:count]).all()):raise RuntimeError(('invalid run',count))
    if timed:return out[0]
    return rec[:count]
def check():
    for s,tau in [(30,.1),(100,.5),(400,.02),(400,1.)]:
        m=model(s,4,12500);w=warm(m,tau);d=init_oe(m,w)
        for method in ('OE','MP'):
            for mode in range(5):
                cfg=dict(eta=.012,beta=2.2,mode=mode)
                calls=798 if method=='MP' else 799
                rec=compute(m,w,d,method,cfg,calls,False,0.)
                assert np.array_equal(rec[:,0],np.arange(2 if method=='MP' else 1,calls+1,2 if method=='MP' else 1))
                q=compute(m,w,d,method,cfg,calls,True,0.)
                err=bound(m,Packed(m),q)
                assert abs(err-rec[-1,2])<1e-9,(err,rec[-1,2])
        print('known-horizon recovery verified',s,tau,flush=True)
if __name__=='__main__':check()
