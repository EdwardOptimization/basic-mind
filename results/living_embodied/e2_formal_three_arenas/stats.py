from runner import *
import csv
from scipy import stats
spec=[('front',X,'late_v'),('front',X,'pure_v'),('front',X,'captures'),('front',R,'late_v'),('front',R,'pure_v'),('front',H,'pure_v'),('rear',X,'late_v'),('rear',X,'pure_v'),('hex12',X,'late_v'),('hex12',X,'pure_v')]
def write(name,rows):
 with open('results/'+name+'.csv','w',newline='') as f:
  c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
def summarize(a,b,s,*_):
 q=dict(np.load(file(a,b,s)))
 v=q['v']*1000
 awake=q['gate']>0
 active=q['ms'][q['update'].astype(bool)]
 diff=q['diff'];up=q['up']
 return dict(arena=a,arm=b,seed=s,healthy_v=v[:1500].mean(),upright=(up[:1500]>0).mean(),healthy_updates=int(q['update'][:1500].sum()),healthy_awake=int(awake[:1500].sum()),healthy_diff=int(diff[:1500].sum()),storm_awake=int(awake[1500:3000].sum()),fall=int(up.min()<=0),return_ms=int(max(np.flatnonzero(awake[15000:])+1,default=0)*20),silent_diff=int(diff[~awake].sum()),recovery_silent=int((~awake[15000:]).sum()),early_v=v[4500:6000].mean(),late_v=v[12000:15000].mean(),pure_v=v[13500:15000].mean(),damage_v=v[3000:15000].mean(),captures=int(q['hit'][3000:15000].sum()),recovery_v=v[15000:].mean(),max_pen_mm=q['pen'].item(),updates=int(q['update'].sum()),p99_ms=float(np.percentile(active,99)) if len(active) else '',**{'start_%02d'%i:v[3000+i*50:3050+i*50].mean() for i in range(15)})
def signed(d):
 d=d[d!=0]
 k=len(d)
 if not k:return 1.,0
 w=stats.rankdata(abs(d))*2
 target=abs(w@np.sign(d))
 sums=np.zeros(1)
 for x in w:sums=np.r_[sums+x,sums-x]
 return np.mean(abs(sums)>=target),k
def holm(p):
 i=np.argsort(p);r=np.empty(10);r[i]=np.minimum(1,np.maximum.accumulate(np.array(p)[i]*np.arange(10,0,-1)))
 return r
def vec(rows,a,b,k,zero=False):
 sub=sorted((r for r in rows if r['arena']==a and r['arm']==b),key=lambda r:r['seed'])
 assert [r['seed'] for r in sub]==list(FORMAL)
 return np.array([0. if zero and r['fall'] else float(r[k]) for r in sub])
def contrasts(rows,zero=False):
 out=[]
 for i,(a,b,k) in enumerate(spec,1):
  d=vec(rows,a,E,k,zero)-vec(rows,a,b,k,zero)
  p,m=signed(d);mu=d.mean()
  half=stats.t.ppf(.975,15)*stats.sem(d)
  t=stats.ttest_1samp(d,0).pvalue if np.ptp(d)>0 else float(mu==0)
  out.append(dict(id=i,arena=a,against=b,metric=k,n=16,mean_diff=mu,ci_low=mu-half,ci_high=mu+half,positive=int((d>0).sum()),m=m,t_p=t,w_p=p))
 for col in ('t','w'):
  for row,p in zip(out,holm([r[col+'_p'] for r in out])):row[col+'_holm']=p
 for r in out:r['passed']=int(r['mean_diff']>0 and max(r['t_holm'],r['w_holm'])<.05)
 return out
def main():
 checkseal()
 rows=[summarize(*j) for j in jobs()]
 for a in arms:write('summary_'+a,[r for r in rows if r['arena']==a])
 for name,z in [('contrasts',False),('sensitivity',True)]:write(name,contrasts(rows,z))
if __name__=='__main__':main()
