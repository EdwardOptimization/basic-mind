from run_l1c import *
import pandas as pd
from scipy import stats
from itertools import product
def summarize(a,s,d):
 m=d['metrics'];v=m[:,0]*1000
 def mean(l,h):return v[l:h].mean()
 z=m[12000:,3]
 snap=next((i*20 for i in range(1491) if not z[i:i+10].any()),30000) if a in arms[:3] else np.nan
 return dict(arm=a,seed=s,healthy=mean(0,1500),upright=m[:1500,2].mean(),updates=m[:1500,4].mean(),noise=mean(1500,3000),false_wake=m[1500:3000,3].mean(),noise_updates=m[1500:3000,4].mean(),injury=mean(3000,12000),early=mean(3000,4000),late=mean(9000,12000),caps=m[9000:12000,1].sum(),late_up=m[9000:12000,2].mean(),climb=mean(9000,12000)-mean(3000,4000),immediate=mean(12000,12250),full=mean(12000,None),snap_ms=snap,pre=d['pre'].mean()*1000,probe=d['post'].mean()*1000,exact=int(d['preacts'].tobytes()==d['postacts'].tobytes()),p99_ms=np.percentile(m[:,6],99)/1000,peak_mm=m[:,5].max()*1000,backward=d['counts'][0],grad=d['counts'][1],replay=d['replay'].item())
def holm(p):
 i=np.argsort(p)
 y=np.maximum.accumulate(np.asarray(p)[i]*np.arange(len(p),0,-1))
 return np.minimum(y[np.argsort(i)],1.)
def contrast(df):
 rows=[]
 for field,pairs in [('late','04 01 02 12'),('caps','04 01 02 12'),('climb','0x 1x 2x'),('immediate','03 23'),('probe','03 23')]:
  for a,b in pairs.split():
   def get(j):return df[df.arm==arms[int(j)]][field].values
   x=get(a)-(get(b) if b!='x' else 0)
   r=stats.rankdata(abs(x[x!=0]))
   obs=abs(r@np.sign(x[x!=0]))
   pw=np.mean([abs(r@sign)>=obs for sign in product([-1,1],repeat=len(r))])
   pt=stats.ttest_1samp(x,0).pvalue if x.std() else float(x.mean()==0)
   h=stats.sem(x)*stats.t.ppf(.975,9)
   rows.append(dict(metric=field,pair=a+b,mean=x.mean(),lo=x.mean()-h,hi=x.mean()+h,t=pt,w=pw,p=max(pt,pw)))
 out=pd.DataFrame(rows)
 for key in ['t','w','p']:out[key+'_holm']=holm(out[key])
 return out
if __name__=='__main__':
 rows=[]
 for a in arms:
  for s in range(101,111):
   with np.load(f'raw/{a}_{s}.npz') as d:rows.append(summarize(a,s,d))
 df=pd.DataFrame(rows)
 df.to_csv('results/per_seed.csv',index=False)
 df.groupby('arm').mean().drop(columns='seed').to_csv('results/summary.csv')
 df[['arm','seed','pre','probe','exact']].to_csv('results/matched_probe.csv',index=False)
 contrast(df).to_csv('results/contrasts.csv',index=False)
 json.dump(dict(device='CPU',reserved_bytes=0,max_p99_ms=df.groupby('arm').p99_ms.max().to_dict(),plastic_weights=1096,local_state_floats=3288,dna_bytes=960),open('results/latency_memory.json','w'),indent=2)
