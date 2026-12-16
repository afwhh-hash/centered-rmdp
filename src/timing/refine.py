from calibrate import *
# Guard against large primal scales that look fast on small instances.
FINAL={'OE':[(.016,.026),(.012,.0325),(.013,.026),(.014,.028),(.015,.03),(.017,.029),(.018,.031)],
       'MP':[(.036,.09),(.032,.065),(.032,.085),(.034,.093),(.039,.086),(.042,.095),(.028,.08)]}
BLOCKS=[(1600,.1,3,3000),(400,.1,6,7000),(400,1.,3,3800),(400,.5,3,3000),(400,.02,3,1500),(800,.1,3,3000),(100,.1,3,2500)]
def main():
    start=clock()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for s,t,n,bud in BLOCKS:
            jobs=[(m,a,b,s,t,seed,bud) for m in ['OE','MP'] for a,b in FINAL[m] for seed in DEV[:n]]
            list(pool.map(run,jobs))
            print('refined',s,t,clock()-start,flush=True)
    records=[];cfg={}
    for m in ['OE','MP']:
        scores=[]
        for a,b in FINAL[m]:
            rows=[run((m,a,b,s,t,seed,bud)) for s,t,n,bud in BLOCKS for seed in DEV[:n]]
            for h in range(5):
                miss=0;avg={};worst=[]
                for s,t,n,bud in BLOCKS:
                    for e in goals(s,t):
                        i=EPS.index(e)
                        vec=[r for r in rows if r['s']==s and r['t']==t]
                        miss+=sum(r['data'][h]['hits'][i] is None for r in vec)
                        vals=[measure(r,h,i) for r in vec]
                        avg[s,t,e]=np.mean(vals);worst.append(max(vals))
                # Equal weight to the three panels, plus a small weight on the slowest development seeds.
                value=np.mean([np.mean([avg[s,.1,.001] for s in [100,400,800,1600]]),np.mean([avg[400,.1,e] for e in EPS]),
                               np.mean([avg[400,t,.001] for t in (1.,.5,.1,.02)])])
                score=math.exp(.8*value+.2*np.mean(worst))
                scores.append((miss,score,a,b,h))
                records.append(dict(method=m,eta=a,beta=b/a,product=b,mode=MODES[h],miss=miss,score=score))
        miss,score,a,b,h=min(scores)
        cfg[m]=dict(eta=a,beta=b/a,product=b,mode=h,output=MODES[h],miss=miss,score=score)
        for z in sorted(scores)[:6]:print(m,z)
    writecsv('dev_finalists.csv',records)
    emit(Path('frozen.json'),cfg)
if __name__=='__main__':main()
