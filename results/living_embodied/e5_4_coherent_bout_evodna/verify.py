import os,sys,runpy
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="28",OMP_DYNAMIC="FALSE",TMPDIR=os.path.abspath("tmp"))
sys.dont_write_bytecode=True
if sys.executable!="/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python": os.execv("/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python",["/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python","-B",*sys.argv])
from run import *
from params import center
from lineage import reconstruct
from review import check_raw
invariants=runpy.run_path('unit.py')['invariants']
import json,math,statistics,collections
from pathlib import Path
def read(key):return list(csv.DictReader(open('results/'+key+'.csv')))
def same(x,y):assert math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-10),(x,y)
def training():
 totals=[0,0];torques=0;winners=[]
 for tag in tags:
  mode,g=encode(tag)
  assert g.dtype=='f' and g.nbytes==136
  assert np.array_equal(g[:8],center[:8])
  stream=iter(read(tag+'_training'))
  pool=[]
  for j in range(1,42):
   file=np.load(f'raw/{tag}_{j:02}.npz');dna=file['dna'];m=file['metrics']
   assert m.shape==((16,16,12) if j==41 else (96,4,12)) and len(dna)==len(m)
   assert np.isfinite(m).all() and np.isfinite(dna).all()
   costs=[(sum(int(y[1]>0 or y[2]>0)+int(y[6]>0 and y[7]>200) for y in x),-sum(y[4]+2*y[5]+y[3]/4 if y[6]>0 else 0 for y in x)/len(x),i) for i,x in enumerate(m)]
   order=sorted(costs)
   for rank,(loss,neg,i) in enumerate(order,1):
    for k,y in enumerate(m[i]):
     r=next(stream);s=(1501+k if j==41 else 1001+4*(j-1)+k)
     mask=[10,160,0,[10,2,40,32,10,8,40,32][k//4 if j==41 else (j-1)%8]][k%4]
     assert (int(r['gen']),int(r['candidate']),int(r['seed']),r['scenario'],int(r['mask']),int(r['loss']),int(r['rank']))==(j,i,s,tests[k%4],mask,loss,rank)
     same(float(r['fitness']),-neg)
     assert np.array_equal(y,np.array(list(r.values())[5:17],float))
     assert y[8]==y[9]==0 and y[10]==6000*mask.bit_count()*(9 if k%4==3 else 8)
     torques+=int(y[10]);totals[int(j==41)]+=1
   if j%5==3 and j<41:pool.append(dna[order[0][2]])
   if j==41:
    assert np.array_equal(dna[1::2],pool)
    assert np.array_equal(dna[order[0][2]],g)
    winners.append((*order[0][:2],int(tag[-1]),mode,tag))
  assert next(stream,None)==None
 assert totals==[61440,1024]
 best=min(winners)[-1]
 assert sha('raw/champion.npz')==sha('raw/'+best+'.npz')
 sel=json.load(open('results/selection.json'))
 assert sel['champion']==best
 for a in groups:assert sel['by_arm'][a]==min(w for w in winners if w[-1].startswith(a))[-1]
 return dict(training=totals[0],selection=totals[1],torque_checks=torques,champion=best)
def exact(vals,two=False):
 mass={0:1}
 for v in vals:
  new=collections.Counter()
  for a,m in mass.items():new[a+v]+=m;new[a-v]+=m
  mass=new
 obs=sum(vals)
 return sum(c for a,c in mass.items() if (abs(a)>=abs(obs) if two else a>=obs))/2**len(vals)
def validation():
 rows=read('validation');timing=read('validation_timing')
 summary=json.load(open('results/summary.json'))
 d=collections.defaultdict(dict)
 checks=0
 for r in rows:
  a,t,s,b,q=r['arm'],r['test'],int(r['seed']),r['branch'],int(r['start'])
  assert a in tags+controls+matched and s in range(3201,3225) and t in tests
  assert all(math.isfinite(float(v)) for k,v in r.items() if k not in ['arm','test','branch'])
  mask=[10,160,0,[10,2,40,32,10,8,40,32][(s-3201)%8]][tests.index(t)] if q>=60 and (q<300 or t=='crawler') else 0
  assert int(r['mask'])==mask and int(r['checks'])==6000*mask.bit_count()
  assert float(r['clock'])<1e-6 and float(r['torque'])==int(r['silent'])==0
  assert int(r['writes'])==(int(r['active']) if b=='live' and a not in controls[1:3] else 0)
  checks+=int(r['checks'])
  assert (b,q) not in d[a,t,s];d[a,t,s][b,q]=r
 assert len(d)==len(timing)==960 and len(rows)==14400
 indiv={(r['arm'],r['test'],int(r['seed'])):r for r in read('individual')}
 reconstructed={}
 for key,x in d.items():
  a,t,s=key;v=indiv[key]
  mother=[x['live',j] for j in range(0,330,30)]
  assert len(x)==(17 if t in tests[:2] else 13)
  stable=all(float(y['low'])>0 for y in mother)
  outcomes=[]
  for j in ([90,120,150,210,270] if t in tests[:2] else [270]):
   y=x['P',j]
   outcomes.append(int(stable and float(y['low'])>0 and int(y['caps'])>0 and float(y['sum_v'])>=60))
  T=-1 if len(outcomes)==1 else next((u for i,u in enumerate([30,60,90,150]) if outcomes[i:i+2]==[1,1]),240)
  assert int(v['T'])==T and int(v['up'])==stable
  pz=(float(x['P',270]['sum_v'])-float(x['Z',270]['sum_v']))/1.5
  assert float(x['Z',270]['w_l1'])==0
  if a in controls[1:3]:assert pz==0
  rec=dict(success=outcomes[-1],learn=int(0<T<=150),both=int(outcomes[-2:]==[1,1]),PZ=pz)
  for k,z in rec.items():same(z,float(v[k]))
  reconstructed[key]=(rec,outcomes)
 def arms_for(a):return [a+'_r1',a+'_r2'] if a in groups else [a]
 def subset(a,t):return [z for (name,test,s),z in reconstructed.items() if name in arms_for(a) and t==test]
 for r in summary['groups']:
  z=subset(r['arm'],r['test']);assert len(z)==r['n']
  assert sum(e[0]['success'] for e in z)==r['success']
  same(statistics.mean(e[0]['PZ'] for e in z),r['PZ'])
 for r in summary['curves']:
  z=subset(r['arm'],r['test']);idx=[30,60,90,150,210].index(r['elapsed'])
  assert sum(e[1][idx] for e in z)==r['success']
  den=sum(e[1][-2] for e in z);held=sum(e[1][-2]*e[1][-1] for e in z)
  assert r['held']==held and den==r['at150'] and r['retention']==(held/den if den else None)
  assert sum(e[0]['learn'] for e in z)==r['T150']
 def score(s,a,t,k):
  return statistics.mean(reconstructed[b,j,s][0][k] for b in arms_for(a) for j in (tests if t=='all' else [t]))
 for r in summary['masks']:
  z=[(v,int(indiv[k]['up'])) for k,(v,_) in reconstructed.items() if k[0] in arms_for(r['arm']) and k[1]=='crawler' and int(d[k]['P',270]['mask'])==r['mask']]
  assert len(z)==r['n'] and sum(1-up for v,up in z)==r['falls']
  assert sum(v['success'] for v,up in z)==r['success']
  same(statistics.mean(v['PZ'] for v,up in z),r['PZ'])
 for r in summary['safety']:
  keys=[k for k in d if k[0] in arms_for(r['arm'])]
  rt=[int(d[k]['live',300]['last_ms']) for k in keys if k[1]!='crawler']
  assert sum(v>200 for v in rt)==r['timeouts'] and max(rt)==r['max_ms']
  assert sum(int(d[k]['live',30]['active']) for k in keys)==r['storm']
  assert max(float(z['active_p99_ms']) for z in timing if z['arm'] in arms_for(r['arm']))==r['max99']
  up_rt=[int(d[k]['live',300]['last_ms']) for k in keys if k[1]!='crawler' and all(float(d[k]['live',j]['low'])>0 for j in range(0,330,30))]
  assert len(up_rt)==r['up_repairs'] and max(up_rt)==r['up_ms'] and sum(v>200 for v in up_rt)==r['up_timeouts']
  for k in keys:
   z=indiv[k]
   assert int(z['up'])==int(all(float(d[k]['live',j]['low'])>0 for j in range(0,330,30)))
   assert int(z['delay'])==(-1 if k[1]=='crawler' else int(d[k]['live',300]['last_ms']))
   for field,tick in [('awake',0),('storm',30)]:assert int(z[field])==int(d[k]['live',tick]['active'])
  assert sum(int(d[k]['live',0]['active']) for k in keys)==r['awake']
  assert sum(min(float(d[k]['live',q]['low']) for q in (0,30))<=0 for k in keys)==r['prefix_fall']
  for t in tests:same(statistics.mean(float(d[k]['live',0]['sum_v'])/1.5 for k in keys if k[1]==t),r[t+'_health'])
  assert max(float(z['all_p99_ms']) for z in timing if z['arm'] in arms_for(r['arm']))==r['all99']
 sel=json.load(open('results/selection.json'))
 assert sel==summary['selection']
 assert len(summary['paired'])==12
 def verify_pair(row,a,b):
  seeds=[i for i in range(3201,3225) if not row['mask'] or int(indiv[a,row['test'],i]['mask'])==row['mask']]
  delta=[score(i,a,row['test'],row['metric'])-score(i,b,row['test'],row['metric']) for i in seeds]
  assert len(seeds)==row['n'] and delta.count(1)==row['wins'] and delta.count(-1)==row['losses']
  same(statistics.mean(delta),row['effect'])
  return exact(delta,True)
 h=0
 for j,r in enumerate(sorted(summary['paired'],key=lambda y:y['p'])):
  assert r['arm']==sel['by_arm'][groups[0]] and r['control'] in ('E3','WP_r2',sel['by_arm'][groups[1]])
  p=verify_pair(r,r['arm'],r['control'])
  same(p,r['p']);h=max(h,min(1,p*(12-j)));same(h,r['holm'])
 for r in summary['matched']:
  n=str(r['repeat'])
  same(verify_pair(r,'Bout-Full_r'+n,'FullOff_r'+n),r['p_desc'])
 return dict(mothers=len(d),probes=len(rows)-11*len(d),torque_checks=checks,bad_torque=0,comparisons=len(summary['paired']),same_dna=len(summary['matched']),hard_safety_passed=sum(r['pass'] for r in summary['safety'] if r['arm'] in tags),graduate=[r['arm'] for r in summary['safety'] if r.get('graduate')])
def replay():
 rows=Path('results/validation.csv').read_text().splitlines()[1:]
 for i,t in enumerate(tags+controls+matched):
  k=[1,3,0,2,0,1,2,3,1,3][i]
  rr,_=evaluate(t,k,3201,1,*encode(t))
  assert rr==[s for s in rows if s.startswith(f'{tests[k]},3201,{t},')]
 old=Path('../e5_3_nodepert_and_consolidation/results/validation.csv').read_text().splitlines()[1:]
 def select(lines):
  return sorted(','.join(x.split(',')[:26]) for x in lines if x.split(',')[2] in controls)
 history=select(old)
 assert len(history)==5760 and history==select(rows)
 return dict(native_lives=10,historical_rows=len(history))
def calibration():
 rr=read('calibration')
 winner=next(x for x in rr if int(x['gain_min'])>1500 and int(x['max_ms'])<=200 and not int(x['opens']) and not int(x['inactive']))
 key=winner['key']
 assert np.array_equal(center[3:6],np.array(key.split('_')[1:],dtype='f'))
 z=read(key)
 lives=collections.defaultdict(list)
 for r in z:
  assert 3001<=int(r['seed'])<=3008 and float(r['torque'])==0
  if r['branch']=='live':lives[r['arm'],r['test'],int(r['seed'])].append(r)
 assert len(lives)==64
 gain=[];repairs=[];falls=[]
 for (a,t,k),x in lives.items():
  assert len(x)==11
  assert all(int(y['active'])==int(y['diff'])==int(y['writes'])==0 for y in x[:2])
  if min(float(y['low']) for y in x[:2])<=0:falls.append([a,t,k])
  else:assert sum(int(y['active']) for y in x[2:10])>0
  if t=='gain':gain.append(sum(int(y['active']) for y in x[2:10]))
  if t!='crawler' and min(float(y['low']) for y in x)>0:repairs.append(int(x[-1]['last_ms']))
 assert max(repairs)<=200 and min(gain)>1500
 return dict(config=key,attempts=len(rr),gain_min=min(gain),gain_mean=statistics.mean(gain),up_repairs=len(repairs),max_ms=max(repairs),prefix_falls=falls)
def main():
 assert __debug__
 if '--create' not in sys.argv:check('checksums')
 check('inputs');check('locked');check('frozen');check('initial');check('history')
 assert Path('LOCK.md').read_text().startswith(Path('LOCK.initial.md').read_text())
 report=dict(lineage=reconstruct(),raw_crosscheck=check_raw(),calibration=calibration(),unit=invariants(),evolution=training(),validation=validation(),replay=replay(),status='PASS')
 dest=Path('results/audit.json')
 if '--create' in sys.argv:dest.write_text(json.dumps(report,indent=2))
 assert json.loads(dest.read_text())==report
 assert sum(p.stat().st_size for p in Path('.').rglob('*') if p.is_file())<150000000
 print(json.dumps(report))
if __name__=='__main__':main()
