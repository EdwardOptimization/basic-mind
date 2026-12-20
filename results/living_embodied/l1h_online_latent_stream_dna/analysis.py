from preflight import *
from seal import require_lock
from statistics_plan import contrasts
def handrow(seed,a):
 active=np.flatnonzero(a[15000:,4])
 v=lambda i,j:1000*a[i:j,0].mean()
 return dict(seed=seed,arm='L1e-HandRef',health_v=v(0,1500),early=v(4500,6000),late_v=v(12000,15000),pure_v=v(13500,15000),late_cap=a[12000:15000,2].sum(),pure_cap=a[13500:15000,2].sum(),injury_cap=a[3000:15000,2].sum(),injury_v=v(3000,15000),upright=np.mean(a[:1500,1]>.7),updates=a[:1500,7].sum(),storm_wake=(a[1500:3000,4]>0).sum(),fall=int(a[:,1].min()<0),switch_ms=(active[-1]+1)*20 if active.size else 0,p99_ms=np.percentile(a[:,8],99)/1000,probe_errors=0,torque=0)
def analyze():
 require_lock()
 pre=precheck()
 assert pre==json.loads(P('results/precheck.json').read_text()) and pre['passed']
 assert json.loads(P('raw/started.json').read_text())['lock']==sha('LOCK.md')
 access=json.loads(P('results/formal_access.json').read_text())
 handaccess=json.loads(P('results/hand_access.json').read_text())
 assert access['pid']!=handaccess['pid'] and access['modules']==[] and access['files']==sorted(files)
 assert handaccess['sources']==json.loads(P('results/reference.json').read_text())['sources']
 A,H,Gs=[np.load('raw/'+k+'.npy',mmap_mode='r') for k in ('formal','hand','formal_genes')]
 assert A.shape==(112,16500,65) and H.shape==(16,16500,65)
 with open('raw/formal.csv') as fd:r=list(csv.DictReader(fd))
 assert len(r)==112 and Gs.shape==(112,26)
 dna=locked()
 scores=[]
 for i,(a,d) in enumerate(zip(A,r)):
  rear=i>=64
  s=301+((i-64)//3 if rear else i//4)
  arm=[0,1,3][(i-64)%3] if rear else i%4
  assert (int(d['seed']),d['arm'])==(s,names[arm])
  assert np.array_equal(Gs[i],randomdna(s) if arm==2 else dna)
  assert float(d['torque'])==float(d['probe_errors'])==float(d['silent_mismatch'])==0
  if arm in [1,3]:assert float(d['norm2'])==0
  check_row(a,d)
  if arm==0:
   stats=np.zeros(6)
   check=c.CDLL('./probe.so')
   check.checkstream(pointer(dna),s,pointer(a),pointer(stats))
   scores.append(stats)
   assert np.max(stats[:5])<1e-6 and abs(stats[5]-float(d['explained']))<1e-10
 assert len(np.unique(Gs[2:64:4],axis=0))==16
 front=r[:64];rear=r[64:]
 for i,h in enumerate(H):
  d=handrow(301+i,h)
  check_row(h,d)
  front.append(d)
 front.sort(key=lambda d:int(d['seed']))
 tests=contrasts(front,rear)
 shadow=np.load('raw/shadow.npy')
 assert shadow.shape==(128,11) and np.array_equal(shadow[:,0],np.arange(128))
 assert (shadow[:,2]==48000).all() and np.max(shadow[:,3:])<1e-9
 c5={}
 for name,group in [('front',front),('rear',rear)]:
  main=[d for d in group if d['arm']==names[0]]
  surviving=[d for d in main if float(d['fall'])==0]
  w=dict(health_mean=values(main,'health_v').mean(),min_upright=values(main,'upright').min(),updates=values(main,'updates').sum(),health_diff=values(main,'mismatch').sum(),storm_lives=int(np.count_nonzero(values(main,'storm_wake'))),max_switch_ms=max(values(surviving,'switch_ms'),default=1e9),n_survive=len(surviving),max_p99_ms=max(values(main,'p99_ms')),silent_diff=values(main,'silent_mismatch').sum(),mean_explained=values(main,'explained').mean(),Q_samples_min=min(values(main,'nQ')))
  w['pass']=bool(w['health_mean']>=450 and w['min_upright']==1 and w['updates']==w['health_diff']==w['storm_lives']==w['silent_diff']==0 and w['max_switch_ms']<=200 and w['max_p99_ms']<.2 and w['Q_samples_min']==1500)
  c5[name]=w
 audit=dict(precheck=pre,C0=dict(passed=True,access=access,hand_pid=handaccess['pid'],dna=sha('raw/stream_dna.npz'),genetic_bytes=dna.nbytes,archive_bytes=P('raw/stream_dna.npz').stat().st_size,shadow_lives=128,bad_channel_checks=int(shadow[:,2].sum()*2),shadow_max=dict(zip('torque gear obs actor torque_counterfactual v xy capture_or_orientation'.split(),shadow[:,3:].max(0).tolist())),stream_max=dict(zip('Q_changes probe_changes nonzero_W replay_diff ortho_error'.split(),np.max(scores,0)[:5].tolist()))),C5=c5,groups={k:all(t['pass'] for t in tests if t['group']==k) for k in ['C1','C2','C3','C4']},lock=sha('LOCK.md'))
 return front,rear,tests,audit
if __name__=='__main__':
 front,rear,tests,audit=analyze()
 for rows,path in [(front,'summary'),(rear,'unseen_rear_summary'),(tests,'contrasts')]:save(rows,'results/'+path+'.csv')
 P('results/audit.json').write_text(json.dumps(audit,indent=2))
 print(json.dumps(audit,indent=2))
