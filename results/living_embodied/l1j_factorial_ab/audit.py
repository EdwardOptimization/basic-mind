from engine import *
from metrics import *
import subprocess,re,ast,json
from replay import replay
import concurrent.futures as cf
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def isolation():
 assert sha(WARM)==SHA
 for file in ['engine.py','train.py','evalset.py','prep.py','pilot.py','brain.hpp','world.cpp','replay.py']:
  s=Path(file).read_text()
  assert not re.search(r'healthy_basis|synergy_stream|\bGate\b|\bcommon\b|%\s*35|\.backward\(|\.grad\b|\bsvd\b|\beigh\b|w_best',s),file
 b=Path('brain.hpp').read_text()
 assert not re.search(r'gear|mask|dead|seed|qfrc|torque|if\s*\([^)]*(speed|cap|v\s*[<>])|fopen|fstream|mujoco|\btime\b',b)
 assert not re.search(r'(fopen|open\(|fstream|system\()',Path('world.cpp').read_text())
 for n in ['healthy_basis.npz','common.py','synergy_stream.py']:
  try:sys.audit('open',str(EXT/('raw' if n.endswith('npz') else '')/n),'r',0)
  except PermissionError:pass
  else:raise AssertionError('file policy')
 assert all(Path(n).name in ['quad_env.py','warm.pt'] for n in seen)
 assert not {'common','synergy_stream'}.intersection(sys.modules)
 assert set(json.loads(Path('raw/dev_reference.json').read_text()))=={str(WARM),*(str(EXT/n) for n in ['common.py','quad_env.py','synergy_stream.py','raw/healthy_basis.npz'])}
 return json.loads(subprocess.check_output(['bash','check.sh']))
def check_train(a):
 from lineage import lineage
 lineage(a)
 t=pd.read_csv('raw/train_'+a+'.csv');u=pd.read_csv('raw/runoff_'+a+'.csv')
 e=pd.read_csv('results/evolution_'+a+'.csv');v=pd.read_csv('raw/val_'+a+'.csv')
 assert len(t)==1536 and len(u)==144 and len(v)==200
 assert list(e.generation)==list(range(25)) and np.allclose(e.val_pure,v.groupby('g').pure.mean())
 assert (v.groupby('g').s.apply(lambda x:sorted(x)==list(range(17,25)))).all()
 assert set(t.s)==set(u.s)==set(range(1,17)) and set(t['mask'])==set(u['mask'])=={2,8,32,128,10,130,40}
 assert list(t.stream)==[stream(int(i))[1] for i in t.s]
 def score(b):
  if b.healthy.mean()<450 or b[['updates','healthy_diff','storm','health_fall','silent_diff']].values.any() or ((b.fall==0)&(b.switch_ms>200)).any():return -10000.
  if a=='B':return b.pure.mean()
  y=np.log1p((55*np.maximum(b.pure,0)+30*np.maximum(b.late,0)+36*b.captures)/10000)*b.survival_ticks/120
  return .8*y.mean()+.2*y.nsmallest(len(y)//4).mean()
 for _,b in t.groupby(['g','i']):
  assert len(b)==4 and np.allclose(score(b),b.fitness)
 for _,b in u.groupby('g'):assert len(b)==16 and np.allclose(score(b),b.fitness)
 path=np.load('raw/path_'+a+'.npz')
 assert path['pop'].shape==(24,16,24)
 for g,b in t.groupby('g'):
  assert b.stream.nunique()==(16 if a=='B' else 4)
  if a!='B':
   assert all(np.all(b[k].to_numpy().reshape(16,4)==b[k].to_numpy()[:4]) for k in ['s','stream','mask'])
 dna=np.load('raw/dna_'+a+'.npz');gen=int(dna['generation'])
 assert gen==u.groupby('g').fitness.first().idxmax()
 assert np.array_equal(dna['z'],path['centers'][gen].astype('f')) and dna['z'].nbytes<1024
 assert np.max(np.ptp(path['sigmas'],axis=1))>0 if a!='B' else np.ptp(path['sigmas'],axis=1).max()==0
 return dict(training=len(u)+len(t),validation=len(v),generation=gen,bytes=dna['z'].nbytes,sha256=sha('raw/dna_'+a+'.npz'))
def replay_one(job):
 phase,arm,s=job
 return replay(s,np.load(f'raw/{phase}_{arm}_{s}.npy'),160 if phase=='rear' else 10)
def ref_shadow(s):
 return replay(s,np.load(f"raw/dev_L1e-HandRef_{s}.npy"),10,True)
def check_data(phase,full=True):
 from evalset import summarize,jobs_for
 file=dict(dev='dev_summary',front='summary',rear='unseen_rear_summary')[phase]
 t=pd.read_csv('results/'+file+'.csv')
 items=list(jobs_for(phase,select(dev()[0])))
 expected={(a,j[0]) for a,j in items}
 if phase!='rear':expected.update(('L1e-HandRef',s) for s in (range(101,109) if phase=='dev' else range(501,517)))
 assert len(t)==len(expected) and set(zip(t.arm,t.seed))==expected
 assert (t.max_tau==0).all() and (t.tau_n==96000).all() and (t.probe_updates==0).all()
 assert (t[t.arm!='L1e-HandRef'].shadow_equal==1).all()
 for r in t.itertuples():
  z=np.load(f'raw/{phase}_{r.arm}_{r.seed}.npy')
  assert z.shape==(T,24) and np.isfinite(z).all()
  assert all(abs(getattr(r,k)-v)<1e-6 for k,v in summarize(z).items())
 if full:
  with cf.ProcessPoolExecutor(12) as pool:
   checks=list(pool.map(replay_one,[(phase,r.arm,r.seed) for r in t.itertuples()]))
   if phase=="dev":
    extra=list(pool.map(ref_shadow,range(101,109)))
    assert all(q["tau"]==0 and q["n"]==96000 and q["max_error"]<1e-6 for q in extra)
  assert all(q['tau']==0 and q['n']==96000 and q['max_error']<1e-6 for q in checks)
  for i in range(0,len(items),16):
   names,jobs=zip(*items[i:i+16])
   out,shadow=batch([(*j,1) for j in jobs],True,16)
   for name,j,r,z in zip(names,jobs,out,shadow):
    assert r['max_tau']==0 and r['tau_n']==96000
    assert np.array_equal(z,np.load(f'raw/{phase}_{name}_{j[0]}.npy'))
  return dict(lives=len(checks),max_error=max(float(q['max_error']) for q in checks),tau_checks=96000*len(t),native_shadows=len(items),handref_shadows=8 if phase=="dev" else 0)
def audit():
 out={'tests':isolation(),'training':{a:check_train(a) for a in ARMS},'dev':check_data('dev')}
 t,_=dev();out['winner']=select(t);out['warm']=SHA
 out['status']='DEV_STOP' if out['winner'] is None else 'DEV_PASS'
 Path('results/audit.json').write_text(json.dumps(out,indent=2))
 print(out)
if __name__=='__main__':audit()
