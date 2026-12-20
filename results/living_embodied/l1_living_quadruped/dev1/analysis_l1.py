import numpy as np,pandas as pd
from scipy import stats
from itertools import product
from run_l1 import ARMS,locked
W={'healthy':(0,1500),'noise':(1500,3000),'injury':(3000,12000),'late':(9000,12000),'first':(12000,12250),'return':(12000,13500)}
tests=[(4,'healthy',m) for m in ('speed','captures')]+[(i,'late',m) for i in (3,4) for m in ('speed','captures')]+[(2,s,'speed') for s in ('noise','first','probe')]+[(1,'late','speed'),(1,'late','captures'),(1,'noise','speed')]
def paired(d):
    mu=d.mean();se=d.std(ddof=1)/np.sqrt(len(d))
    margin=stats.t.ppf(.975,len(d)-1)*se
    pt=2*stats.t.sf(abs(mu)/se,len(d)-1) if se else float(mu==0)
    nz=d[d!=0];rank=stats.rankdata(abs(nz))
    pw=np.mean(abs(np.array(list(product((-1,1),repeat=len(nz))))@rank)>=abs(np.sign(nz)@rank))
    return [mu,mu-margin,mu+margin,pt,pw,max(pt,pw)]
def analyze():
    seeds=locked()['formal']
    rows=[];probes=[];timing=[]
    for a in ARMS:
        for s in seeds:
            with np.load(f'raw/{s}_{a}.npz') as data:
                r=data['rows'];p=data['probes'][:,:,0].mean(1)
                probes.append([a,s,*p,p[1]-p[0]])
                idx=np.flatnonzero(r[12000:,5]==0)
                latency=20*int(idx[0]) if r[11999,5] and len(idx) else -1
                timing.append([a,s,np.quantile(r[:,4],.99),latency,r[:,3].max()])
                for label,(l,h) in W.items():
                    z=r[l:h]
                    rows.append([a,s,label,z[:,0].mean(),z[:,1].sum(),(z[:,2]>.5).mean(),z[:,6].mean(),z[:,8].sum(),z[:,5].mean()])
    out=pd.DataFrame(rows,columns='arm seed window speed captures upright duty recruits active'.split())
    pr=pd.DataFrame(probes,columns='arm seed pre post delta'.split())
    out.to_csv('results/per_seed.csv',index=False)
    pr.to_csv('results/matched_probe.csv',index=False)
    out.groupby(['arm','window']).mean(numeric_only=True).drop(columns='seed').to_csv('results/summary.csv')
    pd.DataFrame(timing,columns='arm seed p99_ms snap_ms penetration_mm'.split()).to_json('results/latency_memory.json',orient='records')
    def values(a,w,m):
        if w=='probe':return pr[pr.arm==a].delta.to_numpy()
        return out[(out.arm==a)&(out.window==w)][m].to_numpy()
    eff=pd.DataFrame([[ARMS[i],w,m,*paired(values(ARMS[0],w,m)-values(ARMS[i],w,m))] for i,w,m in tests],columns='against window metric effect lo hi t_p w_p joint'.split())
    order=np.argsort(eff.joint.to_numpy())
    eff.loc[order,'holm']=np.minimum(1,np.maximum.accumulate(eff.joint.to_numpy()[order]*np.arange(len(order),0,-1)))
    eff.to_csv('results/contrasts.csv',index=False)
if __name__=='__main__':analyze()
