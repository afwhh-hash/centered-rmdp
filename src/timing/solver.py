from experiment import *
from scipy import sparse
from scipy.sparse.linalg import spsolve
import subprocess
here=Path(__file__).resolve().parent
so=here/'engine.so'
if not so.exists() or so.stat().st_mtime<max((here/f).stat().st_mtime for f in ('kernel.cpp','engine.cpp')):
    subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-fPIC','-fno-math-errno',
                    '-dynamiclib' if sys.platform=='darwin' else '-shared', str(here/'engine.cpp'),'-o',str(so)],check=True)
olib=ctypes.CDLL(str(so))
olib.run.argtypes=[I,I,P,P,P,D,D,D,P,P,P,P,D,D,D,I,I,I,I,P,P]
olib.run.restype=I
def init_oe(m,w):
    # Reuse q from the certification step. Recompute nature once for the KKT reset.
    c,_,q,b,k,tw,p=w
    s,a=m.reward.shape
    d=np.empty_like(p.p)
    fresh=p.q(c,d)
    assert sup(fresh,q)<1e-10
    mat=m.gamma*np.exp((q-c[:,None])/m.alpha)*m.prior
    jt=sparse.coo_matrix(((mat.ravel()[:,None]*d).ravel(),
        (p.ix.ravel(),np.repeat(np.arange(s),a*B))),shape=(s,s)).tocsc()
    dual=spsolve(sparse.eye(s,format='csc')-jt,np.ones(s))
    assert np.isfinite(dual).all()
    return dual
import functools
MODES=['full','half','quarter','tenth','last']
def iterate(m,w,dual,method,eta,beta,calls,mode=-1,period=50):
    s,a=m.reward.shape
    c,v,q,b,k,tw,p=w
    assert calls%period==0 and period%2==0
    rec=np.empty((calls//period*(5 if mode<0 else 1),4))
    out=np.full((4,s,a),np.nan)
    count=olib.run(s,a,p.ip,p.pp,ptr(m.reward),m.gamma,m.alpha,RADIUS,ptr(c),ptr(q),ptr(dual),
           p.hp,b,eta,beta,calls,int(method=='MP'),mode,period,ptr(rec),ptr(out))
    if count<1 or not np.isfinite(rec[:count]).all():raise RuntimeError(('invalid run',count))
    return rec[:count],out
