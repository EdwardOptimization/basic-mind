"""Exit 1 for invalid evidence, 2 for a valid pre-gate stop, 0 for completed formal evaluation."""
from tables import *
def ensure(x,msg):
 if not x:raise RuntimeError(msg)
def population():
 m=prior(0).astype(float);v=m*0
 total=0;seen=set()
 for g in range(1,65):
  a=np.load('raw/gen%02d.npz'%g)
  r=np.random.default_rng(72100+g)
  seeds=r.choice(16,8,replace=False)+1
  seen.update(seeds)
  assert np.array_equal(seeds,a['seeds']) and all(inj(i)!=160 for i in seeds)
  eps=r.standard_normal((128,52));sd=.24*.42**((g-1)/63)
  assert np.array_equal(a['genes'],np.concatenate([m+sd*eps,m-sd*eps]).astype('f'))
  x=a['metrics']
  assert x.shape==(256,8,18) and np.isfinite(x).all()
  assert np.all(x[:,:,16]==9250) and np.all(x[:,:,17]==0) and (x[:,:,13]>0).any()
  assert (a['track'][:,16]==9250).all() and a['track'].shape==(8,18)
  total+=x.shape[0]*x.shape[1]
  # Rebuild lexicographic ordering and mirrored utility independently.
  food=np.mean(.11*x[:,:,5]+.001*x[:,:,11],axis=1)
  viol=(x[:,:,14]+x[:,:,7]+np.maximum(x[:,:,8]*.05-10,0)*(1-x[:,:,10])).mean(1)
  assert np.allclose(food,a['food']) and np.allclose(viol,a['viol'])
  rank=sorted(range(256),key=lambda i:(-viol[i],food[i]))
  u=np.argsort(rank)/255-.5
  z=eps.T@(u[:128]-u[128:])
  v=.85*v+.095*z/max(np.linalg.norm(z),1e-20)
  if np.linalg.norm(v)>.19:v*=.19/np.linalg.norm(v)
  assert np.allclose(a['before'],m,rtol=0,atol=1e-10)
  m+=v
  assert 0<np.linalg.norm(v)<=.1900001 and np.allclose(v,a['v'],atol=1e-10,rtol=0)
  assert np.allclose(m,a['after'],atol=1e-10,rtol=0)
 assert total==131072 and seen==set(range(1,17))
 assert np.array_equal(m.astype('f'),final())
 assert Path('raw/evo_dna_warp.npz').stat().st_size<1024 and final().nbytes==208
def lives(rows,seeds,side):
 group=arms[:5 if side=='front' else 3]
 assert [(int(r['seed']),r['arm']) for r in rows]==[(s,k) for s in seeds for k in group]
 for r in rows:
  seed=int(r['seed']);arm=r['arm']
  with np.load('raw/%s_%d_%s.npz'%(side,seed,arm)) as f:
   x=f['trace'];t=f['times']
   assert x.shape==(16500,5) and np.isfinite(x).all() and np.all(t>=0)
   if arm!=arms[3]:assert np.array_equal(f['dna'],prior(10000+seed) if arm==arms[2] else final())
   for j,(b,e) in enumerate([(0,1500),(1500,3000),(4500,6000),(12000,15000),(13500,15000),(3000,15000),(15000,16500)]):
    k=names[j] if j<6 else 'return_v'
    avg=np.mean(x[b:e,0],dtype=float)*1000
    assert abs(avg-float(r[k]))<.02,(arm,seed,k,avg,r[k])
   assert x[:1500,1].sum()==float(r['health_on']) and x[1500:3000,1].sum()==float(r['storm_on'])
   assert x[1499,2]==float(r['health_updates']) and x[-1,2]==float(r['updates']) and np.all(x[13500:15000,2]==x[13499,2])
   if arm in (arms[1],arms[4]):assert x[-1,2]==0
   assert np.max(x[:,3])==float(r['fall'])
   assert np.max((1+np.where(x[15000:,1]>0)[0])*20,initial=0)==float(r['return_ms'])
   assert float(r['ticks'])==16500 and float(r['torque'])==0
   assert np.allclose(np.percentile(t,99,axis=0),[float(r['p99_ms']),float(r['total_p99_ms'])])
def bench():
 rows=read('results/speed_bench.csv')
 for B in [1024,2048,4096,8192]:
  group=[x for x in rows if int(x['B'])==B]
  assert sum(i['kind']=='physics' for i in group)==3 and sum(i['kind']=='loop' for i in group)==1
  for x in group:
   t=float(x['seconds']);n=int(x['ticks'])
   assert 0<float(x['peak_pool_MiB'])<6600
   if x['kind']=='loop':
    assert n==9250 and int(x['completed'])==B and float(x['updates'])>0 and np.isclose(B/t,float(x['life_s']))
   elif x['kind']=='empty_10s':assert t>=10 and not x['other_before'] and not x['other_after']
   assert np.isclose(float(x['loop_sps'] or x['physics_sps']),n*B*4/t)
def main():
 ensure(__debug__,'run without -O')
 for f in ['protocol','implementation','evaluation','freeze']:
  subprocess.run(['sha256sum','--quiet','-c','raw/'+f+'.sha256'],check=True)
 for f in ['LOCK.md','REPORT.md','figures/e1b_warp_gpu_engine.png']:
  assert Path(f).stat().st_size>1024
 population();bench()
 for j in range(1,17):
  priorrows=read('raw/prior%02d.csv'%j)
  assert [int(r['seed']) for r in priorrows]==list(range(17,25)) and all(float(r['ticks'])==16500 and int(r['draw'])==j for r in priorrows)
 for g in range(0,65,16):
  assert [int(r['seed']) for r in read('raw/cpu_track%02d.csv'%g)]==list(range(17,25))
 dev=read('results/dev_summary.csv');lives(dev,range(101,109),'front')
 evo,sim,a=audit()
 assert len(evo)==65 and len(sim)==48 and a['first_action_max']<1.e-5 and a['first_qpos_max']<1.e-5
 for p,arr in [('evolution',evo),('sim2sim',sim)]:
  assert read('results/'+p+'.csv')==[{k:str(v) for k,v in row.items()} for row in arr]
 assert json.loads(Path('results/audit.json').read_text())==a
 assert all(a[k]==v for k,v in json.loads(Path('raw/gates.json').read_text()).items())
 print('Evidence PASS | 64 updates | 131072 training lives | 48 matched pairs | 40 dev lives')
 print('Gate 1',a['pass1'],'Gate 2',a['pass2'])
 if not (a['pass1'] and a['pass2']):
  assert not any(Path(f).exists() for f in ['results/summary.csv','results/unseen_rear_summary.csv','results/contrasts.csv','raw/formal_release.sha256'])
  import re
  assert not any(re.search(r'(front_|rear_|hand)(60[1-9]|61[0-6])\b|(?:front_|rear_)(60[1-9]|61[0-6])_',f.name) for f in Path('raw').iterdir())
  print('PRE-GATE STOP | formal lives 0')
  return 2
 subprocess.run(['sha256sum','--quiet','-c','raw/formal_release.sha256'],check=True)
 f=read('results/summary.csv');r=read('results/unseen_rear_summary.csv')
 lives(f,range(601,617),'front');lives(r,range(601,617),'rear')
 out=contrasts(f,r)
 assert read('results/contrasts.csv')==[{k:str(v) for k,v in row.items()} for row in out]
 print('Formal evidence PASS | hypotheses supported',sum(x['passed'] for x in out),'/ 8')
 return 0
if __name__=='__main__':sys.exit(main())
