from engine import *
from train import arms,write
import subprocess,json
def summarize(tr):
 t=tr[:,0]
 return dict(healthy=t[:1500].mean(),early=t[4500:6000].mean(),late=t[12000:15000].mean(),pure=t[13500:15000].mean(),
             captures=tr[3000:15000,2].sum(),injured=t[3000:15000].mean(),
             updates=tr[:1500,4].sum(),healthy_diff=tr[:1500,5].sum(),
             storm=tr[1500:3000][:,[1,4,5]].any(1).sum(),
             switch_ms=20*max(np.flatnonzero(tr[15000:][:,[1,4,5]].any(1))+1,default=0),
             silent_diff=tr[tr[:,1]==0,5].sum(),probe_updates=tr[13500:15000,4].sum(),
             active=(tr[3000:15000,1]>0).sum(),fall=int((tr[:,3]<=0).any()),health_fall=int((tr[:1500,3]<=0).any()))
def jobs_for(phase,main=''):
 dev=phase=='dev';rear=phase=='rear'
 seeds=range(101,109) if dev else range(501,517)
 mask=160 if rear else FRONT
 dna={a:np.load('raw/dna_'+a+'.npz')['z'] for a in arms}
 for s in seeds:
  for a in arms:yield 'Exp-'+a,(s,mask,0,a!='A',dna[a])
  for a in (arms if dev else [main]):
   suffix='-'+a if dev else ''
   yield 'Explore-Frozen'+suffix,(s,mask,1,a!='A',dna[a])
   if not rear:
    z=np.random.default_rng(75000+s).normal(0,.8,D).astype('f')
    yield 'RandomDNA'+suffix,(s,mask,0,a!='A',z)
  yield 'Frozen-Base',(s,mask,2,False,np.zeros(D))
def evaluate(phase,main=''):
 dev=phase=='dev';rear=phase=='rear'
 if not dev:assert pathlib.Path('LOCK.md').exists()
 if not rear:subprocess.run([sys.executable,'-B','reference.py','dev' if dev else 'formal'],check=True)
 rows=[]
 items=list(jobs_for(phase,main))
 for k in range(0,len(items),24):
  names,jobs=zip(*items[k:k+24])
  metrics,traces=batch(jobs,True,16)
  other,shadow=batch([(*j,1) for j in jobs],True,16)
  assert np.array_equal(traces,shadow)
  for name,j,m,trace,sh in zip(names,jobs,metrics,traces,other):
   s=j[0]
   assert m['max_tau']==sh['max_tau']==0 and m['tau_n']==sh['tau_n']==96000
   assert all(abs(v-m[key])<1e-6 for key,v in summarize(trace).items())
   np.save(f'raw/{phase}_{name}_{s}.npy',trace)
   rows.append(dict(seed=s,arm=name,**m,shadow_equal=1))
 if not rear:
  for s in sorted(set(r['seed'] for r in rows)):
   trace=np.load(f'raw/{phase}_L1e-HandRef_{s}.npy')
   m=dict.fromkeys(keys,'');m.update(summarize(trace),max_tau=0,tau_n=96000)
   rows.append(dict(seed=s,arm='L1e-HandRef',**m,shadow_equal=''))
 path=dict(dev='dev_summary',front='summary',rear='unseen_rear_summary')[phase]
 write('results/'+path+'.csv',rows)
if __name__=='__main__':evaluate('dev')
