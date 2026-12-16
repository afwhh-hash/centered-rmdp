// Small, single-thread kernels for the benchmark's positive-radius, B=6 rows.
// No model data or reference values are built into this file.
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#include <cstddef>
using std::vector;
using std::exp;
using std::log;
using std::max;
using std::min;
constexpr int B=6;
static inline double clip(double x,double lo,double hi){return min(hi,max(lo,x));}

// KL(q || p) <= radius. Use t=span/temperature and x=(v-min)/span.
// KL(t) = -t E_t x - log Z_t, KL'(t) = t Var_t(x).
// Warm scalar roots only affect the cost of the inner solve.
static inline double row(const int *ix,const double *p,const double *v,
                         double radius, double &hint,double *dist) {
    double lo=v[ix[0]], hi=lo, x[B], w[B];
    for(int j=1;j<B;j++){lo=min(lo,v[ix[j]]);hi=max(hi,v[ix[j]]);}
    if(hi==lo) {
        if(dist)for(int j=0;j<B;j++)dist[j]=p[j];
        return lo;
    }
    const double span=hi-lo;
    double mass=0.,mn=0.,m2=0.;
    for(int j=0;j<B;j++){
        x[j]=(v[ix[j]]-lo)/span;
        if(!x[j])mass+=p[j];
        mn+=p[j]*x[j]; m2+=p[j]*x[j]*x[j];
    }
    if(mass>=exp(-radius)) {
        if(dist)for(int j=0;j<B;j++)dist[j]=x[j]?0.:p[j]/mass;
        return lo;
    }
    double l=0.,h=std::numeric_limits<double>::infinity();
    double t=(hint>0.? hint:min(4.,sqrt(2.*radius/max(1e-14,m2-mn*mn))));
    for(int it=0;it<110;it++) {
        double z=0.,f=0.,ss=0.;
        for(int j=0;j<B;j++){
            w[j]=p[j]*exp(-t*x[j]); z+=w[j]; f+=w[j]*x[j]; ss+=w[j]*x[j]*x[j];
        }
        f/=z;
        const double err=-t*f-log(z)-radius;
        if(std::abs(err)<3.e-14 || h-l<2.e-14*t){
            if(dist)for(int j=0;j<B;j++)dist[j]=w[j]/z;
            hint=t;
            return lo+span*f;
        }
        if(err<0.)l=t;else h=t;
        double deriv=t*(ss/z-f*f);
        double next=(deriv>0.)? t-err/deriv: -1.;
        if(!(next>l && next<h && next<=4*t && next>=.25*t))
            next=std::isfinite(h)? .5*(l+h) : t*2.;
        t=next;
    }
    return std::numeric_limits<double>::quiet_NaN();
}
extern "C" int rows(int n,const int *ix,const double *p,const double *v,
                    double radius,double *hint,double *out,double *dist){
    for(int i=0;i<n;i++){
        out[i]=row(ix+B*i,p+B*i,v,radius,hint[i],dist?dist+B*i:nullptr);
        if(!std::isfinite(out[i]))return i+1;
    }
    return 0;
}
