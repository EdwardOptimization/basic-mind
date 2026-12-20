import numpy as np
from scipy.stats import t as student
def exact(d):
 a=abs(d[d!=0])
 if len(a)==0:return 1.
 rank=np.array([1+(a<x).sum()+.5*((a==x).sum()-1) for x in a])
 observed=abs(rank@np.sign(d[d!=0]))
 sums=np.array([0.])
 for r in rank:sums=np.concatenate([sums+r,sums-r])
 return float(np.mean(abs(sums)>=observed))
def holm(ps):
 order=np.argsort(ps);sorted_p=np.array(ps)[order]
 adjusted=np.minimum(1,np.maximum.accumulate(sorted_p*np.arange(len(ps),0,-1)))
 return adjusted[np.argsort(order)]
def contrasts(front,rear):
 main='CrutchFree-StreamDNA';frozen='Explore-Frozen'
 def col(rows,arm,k):
  byseed={int(r['seed']):float(r[k]) for r in rows if r['arm']==arm}
  assert sorted(byseed)==list(range(301,317))
  return np.array([byseed[s] for s in sorted(byseed)])
 results=[]
 for c,other,fields in [('C1',frozen,['late_v','late_cap']),('C1','Frozen-Base',['pure_v']),('C1','early',['late_v']),('C2','RandomDNA',['late_v','pure_v']),('C3','L1e-HandRef',['late_v','pure_v']),('C4',frozen,['late_v','pure_v'])]:
  for k in fields:
   data=rear if c=='C4' else front
   x=col(data,main,k);y=col(data,other,k) if other!='early' else col(data,main,'early')
   d=x-y
   se=d.std(ddof=1)/4
   pt=float(student.sf(abs(d.mean()/se),15)*2) if se>0 else float(d.mean()==0)
   ci=student.ppf(.975,15)*se
   results.append(dict(group=c,compared_with=other,metric=k,n=16,main=x.mean(),control=y.mean(),diff=d.mean(),wins=int((d>0).sum()),lo=d.mean()-ci,hi=d.mean()+ci,p_t=pt,p_w=exact(d)))
 for method in ['t','w']:
  for r,p in zip(results,holm([r['p_'+method] for r in results])):r['holm_'+method]=p
 for r in results:r['pass']=bool(max(r['holm_t'],r['holm_w'])<.05 and r['diff']>0)
 return results
