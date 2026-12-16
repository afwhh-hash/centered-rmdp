#include "kernel.cpp"
#include <chrono>
using timer=std::chrono::steady_clock;
struct Block {
 vector<double> y,q,mu,lam,ly,lq;
 Block(int s,int n):y(s),q(n),mu(s),lam(n),ly(s),lq(n){}
};
extern "C" int horizon(int s,int a,const int *ix,const double *p,const double *r,
 double gamma,double alpha,double radius,const double *c,const double *start,
 const double *dual_init,const double *initial_hints,double cert,
 double eta,double beta,int calls,int mp,int mode,int period,int timed,double target,double *record,double *out) {
    auto t0=timer::now();
    int n=s*a, stride=period/(1+mp), budget=calls/(1+mp);
    double nu=1./a,w=cert/alpha,ylo=-w-.15,yhi=w+.15;
    double dual=s/(1.-gamma)*exp(2*w)+.5;
    vector<double> hint(initial_hints,initial_hints+n),checkhint(hint),v(s),sum(n),lb(n),ub(n),qhat(n);
    Block z(s,n),g(s,n),prev(s,n),pred(s,n);
    for(int i=0;i<s;i++){
        z.y[i]=1.;z.mu[i]=clip(dual_init[i],-dual,dual);
        for(int j=i*a;j<(i+1)*a;j++){
            z.lam[j]=clip(nu*dual_init[i],0.,dual);
            z.lq[j]=(start[j]-c[i])/alpha; z.q[j]=exp(z.lq[j]);
            lb[j]=z.lq[j]-gamma*w-.15;ub[j]=z.lq[j]+gamma*w+.15;
        }
    }
    auto F=[&](const Block& x){
        for(int i=0;i<s;i++){ v[i]=c[i]+alpha*x.ly[i];g.y[i]=x.mu[i]-1.;}
        for(int i=0;i<s;i++) {
            double qav=0.;
            for(int j=i*a;j<(i+1)*a;j++) {
                double d[B];const int *cols=ix+B*j;
                const double val=row(cols,p+B*j,v.data(),radius,hint[j],d);
                if(!std::isfinite(val))return false;
                const double m=exp((r[j]-c[i]+gamma*val)/alpha);
                const double scale=gamma*m*x.lam[j];
                for(int l=0;l<B;l++)g.y[cols[l]]-=scale*d[l]/x.y[cols[l]];
                g.q[j]=x.lam[j]-nu*x.mu[i];g.lam[j]=m-x.q[j];qav+=x.q[j];
            }
            g.mu[i]=nu*qav-x.y[i];
        }
        return true;
    };
    auto step=[&](Block& b,bool extrap){
        for(int i=0;i<s;i++){
            b.ly[i]=clip(z.ly[i]-eta*(extrap?2*g.y[i]-prev.y[i]:g.y[i]),ylo,yhi);
            b.y[i]=exp(b.ly[i]);
            b.mu[i]=clip(z.mu[i]-beta*(extrap?2*g.mu[i]-prev.mu[i]:g.mu[i]),-dual,dual);
        }
        for(int j=0;j<n;j++){
            b.lq[j]=clip(z.lq[j]-eta*(extrap?2*g.q[j]-prev.q[j]:g.q[j]),lb[j],ub[j]);
            b.q[j]=exp(b.lq[j]);
            b.lam[j]=clip(z.lam[j]-beta*(extrap?2*g.lam[j]-prev.lam[j]:g.lam[j]),0.,dual);
        }
    };
    // Only keep prefix sums that a later checkpoint will actually use.
    auto left=[](int k,int h){return h==0?0:h==1?k/2:h==2?3*k/4:h==3?9*k/10:k-1;};
    vector<int> save(budget+1,-1);
    int slots=0;
    if(!timed)for(int k=stride;k<=budget;k+=stride)for(int h=1;h<=3;h++)if(mode<0||mode==h){
        int l=left(k,h);if(l && save[l]<0)save[l]=slots++;
    }
    vector<vector<double>> hist(slots);
    int nout=0;
    for(int k=1;k<=budget;k++){
        if(!F(z))return -k;
        if(mp){step(pred,false);if(!F(pred))return -k;step(z,false);}
        else{step(z,k>1);std::swap(prev,g);}
        const Block& x=mp?pred:z;
        if(mode!=4 && (!timed || k>left(budget,mode)))for(int j=0;j<n;j++)sum[j]+=x.q[j];
        if(save[k]>=0)hist[save[k]]=sum;
        if(timed){
            if(k<budget)continue;
            int len=k-left(k,mode);
            for(int j=0;j<n;j++)
                out[j]=c[j/a]+alpha*log(mode==4?x.q[j]:sum[j]/len);
            return 1;
        }
        if(k%stride)continue;
        for(int h=0;h<5;h++)if(mode<0||h==mode){
            int l=left(k,h);const double *old=(l && h!=4)?hist[save[l]].data():nullptr;
            for(int i=0;i<s;i++){
                double tot=0;
                for(int j=i*a;j<(i+1)*a;j++){
                    double avg=h==4?x.q[j]:(sum[j]-(old?old[j]:0.))/(k-l);
                    tot+=avg;qhat[j]=c[i]+alpha*log(avg);
                }
                v[i]=c[i]+alpha*log(tot*nu);
            }
            double err=0;
            for(int j=0;j<n;j++){
                double val=row(ix+j*B,p+j*B,v.data(),radius,checkhint[j],nullptr);
                double diff=r[j]+gamma*val-qhat[j];
                if(!std::isfinite(diff))return -k;
                err=max(err,std::abs(diff));
            }
            err/=(1-gamma);
            double *rec=record+4*nout++;
            rec[0]=k*(mp+1);rec[1]=h;rec[2]=err;
            if(mode>=0)for(int b=0;b<4;b++)if(err<=1.e-2/std::pow(10.,b) && std::isnan(out[b*n]))
                std::copy(qhat.begin(),qhat.end(),out+b*n);
            rec[3]=std::chrono::duration<double>(timer::now()-t0).count();
            if(mode>=0 && err<=target)return nout;
        }
    }
    return nout;
}
