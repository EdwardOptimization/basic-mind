import numpy as np,pandas as pd
from scipy import stats
from itertools import product
from run_l1b import ARMS
L,S,O,R,P=ARMS
tests=[(P,'healthy'),(P,'healthy_caps'),(R,'late'),(R,'late_caps'),(P,'late'),(P,'late_caps'),(O,'noise'),(O,'immediate'),(O,'post'),(S,'late'),(S,'late_caps'),(S,'noise')]
def paired(x):
    n=len(x)
    lo,hi=x.mean()+np.array([-1,1])*stats.t.ppf(.975,n-1)*stats.sem(x)
    pt=stats.ttest_1samp(x,0).pvalue if np.ptp(x) else float(x[0]==0)
    y=x[x!=0]
    ranks=stats.rankdata(abs(y))
    signs=np.array(list(product([-1,1],repeat=len(y))))
    pw=np.mean(abs(signs@ranks)>=abs(np.sign(y)@ranks))
    return x.mean(),lo,hi,pt,pw
def holm(p):
    idx=np.argsort(p)
    return np.minimum(1,np.maximum.accumulate(np.array(p)[idx]*np.arange(len(p),0,-1)))[np.argsort(idx)]
def summarize():
    rows=[];probes=[]
    for arm in ARMS:
        for seed in range(101,111):
            z=np.load(f'raw/{arm}_{seed}.npz')
            a=z['trace']
            d=dict(arm=arm,seed=seed,p99=np.percentile(a[:,4],99),duty=a[:1500,8].mean(),false=a[1500:3000,7].sum(),clean=int(a[:3000,7].sum()==0 and a[3000:12000,7].sum()==1))
            for key,b in zip(['healthy','noise','early','late','return','immediate'],[*np.split(a,[1500,3000,9000,12000]),a[12000:12250]]):
                d[key]=b[:,0].mean()
                d[key+'_caps']=b[:,1].sum()
                d[key+'_up']=b[:,2].mean()
            if arm in ARMS[:3]:
                d.update(pre=z['3000'][:,0].mean(),post=z['12000'][:,0].mean())
                probes.append([arm,seed,d['pre'],d['post'],np.array_equal(z['3000'],z['12000'])])
            rows.append(d)
    df=pd.DataFrame(rows)
    df.to_csv('results/per_seed.csv',index=False)
    df.groupby('arm').mean().to_csv('results/summary.csv')
    pd.DataFrame(probes,columns=['arm','seed','pre','post','equal']).to_csv('results/matched_probe.csv',index=False)
    contrasts=[]
    for rival,k in tests:
        contrasts.append([rival,k,*paired(df[df.arm==L][k].values-df[df.arm==rival][k].values)])
    c=pd.DataFrame(contrasts,columns=['rival','metric','effect','low','high','t','w'])
    for k in ['t','w']:c[k+'_holm']=holm(c[k])
    c['pass']=(c.t_holm<.05)&(c.w_holm<.05)
    c.to_csv('results/contrasts.csv',index=False)
if __name__=='__main__':summarize()
