import numpy as np,pandas as pd
from pathlib import Path
ARMS=['A','B','AB']
def dev():
 data=pd.read_csv('results/dev_summary.csv')
 stats=[]
 for a in ARMS:
  def group(name):return data[data.arm==name].sort_values('seed').set_index('seed')
  x=group('Exp-'+a);f=group('Explore-Frozen-'+a);r=group('RandomDNA-'+a)
  assert list(x.index)==list(f.index)==list(r.index)==list(range(101,109))
  g=int(np.load('raw/dna_'+a+'.npz')['generation'])
  evo=pd.read_csv('results/evolution_'+a+'.csv').set_index('generation')
  v=evo.loc[g,'val_pure'];v0=evo.loc[0,'val_pure']
  switch=x.loc[x.fall==0,'switch_ms'].max()
  row=dict(arm=a,g=g,gen0=v0,val=v,gain=v-v0,healthy=x.healthy.mean(),health_fall=x.health_fall.sum(),
   updates=x.updates.sum(),healthy_diff=x.healthy_diff.sum(),storm=(x.storm>0).sum(),switch=switch,
   silent=x.silent_diff.sum(),p99=x.p99_us.max(),falls=x.fall.sum(),median=x.pure.median(),pure=x.pure.mean(),
   late=x.late.mean(),ge40=(x.pure>=40).sum(),vs_explore=(x.late-f.late).mean(),vs_random=(x.late-r.late).mean(),
   rise=(x.late-x.early).mean(),early=x.early.mean(),pure_vs_explore=(x.pure-f.pure).mean())
  fail=[k for k,limit in dict(gain=25,median=60,pure=75,late=80,ge40=6,vs_explore=35,vs_random=30,rise=20,healthy=450).items() if not row[k]>=limit]
  fail.extend(k for k in ['health_fall','updates','healthy_diff','storm','silent'] if row[k]!=0)
  if not switch<=200:fail.append('switch')
  if not row['p99']<200:fail.append('p99')
  row['failed']=','.join(fail);stats.append(row)
 return pd.DataFrame(stats).set_index('arm'),data
def select(t):
 win=t[t.failed=='']
 if len(win)==0:return None
 return (win.pure+win.val).idxmax()
def tests(main):
 m='Exp-'+main;other='Exp-B' if main=='A' else 'Exp-A'
 f='Explore-Frozen'
 return [('front',m,f,'late'),('front',m,f,'pure'),('front',m,'Frozen-Base','pure'),('front',m,m,'rise'),
 ('front',m,'RandomDNA','late'),('front',m,'RandomDNA','pure'),('front',m,'L1e-HandRef','pure'),
 ('front','Exp-AB','Exp-A','pure'),('front','Exp-AB','Exp-B','pure'),('front',other,f,'pure'),
 ('rear',m,f,'late'),('rear',m,f,'pure')]
def analysis(main):
 from scipy.stats import rankdata,ttest_1samp
 def holm(v):
  idx=np.argsort(v);y=np.array(v)[idx];return np.minimum(1,np.maximum.accumulate(y*np.arange(12,0,-1)))[np.argsort(idx)]
 rows=[]
 for phase,a,b,k in tests(main):
  t=pd.read_csv('results/'+('summary.csv' if phase=='front' else 'unseen_rear_summary.csv'))
  def vec(name,metric):
   z=t[t.arm==name].set_index('seed').sort_index();assert list(z.index)==list(range(501,517))
   return z[metric].values
  d=vec(a,'late')-vec(b,'early') if k=='rise' else vec(a,k)-vec(b,k)
  r=rankdata(abs(d[d!=0]));obs=abs(r@np.sign(d[d!=0]))
  signs=2*((np.arange(1<<len(r))[:,None]>>np.arange(len(r)))&1)-1
  w=np.mean(abs(signs@r)>=obs)
  p=ttest_1samp(d,0).pvalue if d.std()>0 else float(d.mean()==0)
  rows.append(dict(phase=phase,a=a,b=b,metric=k,delta=d.mean(),se=d.std(ddof=1)/4,t=p,w=w))
 tab=pd.DataFrame(rows);tab['ht']=holm(tab.t);tab['hw']=holm(tab.w)
 tab['pass']=(tab.ht<.05)&(tab.hw<.05)&(tab.delta>0)
 return tab
