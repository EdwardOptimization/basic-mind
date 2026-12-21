"""Exit 2 only for the verified, sealed F1 dev stop. Any failed assertion is an audit failure."""
import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
if not __debug__:raise RuntimeError('verification requires assertions')
if os.environ.get('F1_ENV')!='yes':
 os.environ.update(F1_ENV='yes',TMPDIR=str(Path('tmp').resolve()),OMP_NUM_THREADS='28',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(Path('tmp').resolve()))
 os.execv('/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python',['python','-B',*sys.argv])
import run, csv,math,json,statistics as stats
import numpy as np
from collections import defaultdict,Counter
def read(name):
 with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def close(a,b):
 assert math.isclose(float(a),float(b),abs_tol=1e-9,rel_tol=1e-8),(a,b)
def sign_test(a):
 return sum(sum(x for i,x in enumerate(a) if mask>>i&1)<=1e-12 for mask in range(256))/256
def check_directions():
 states=read('dev_state');p=read('dev_branches');q=read('dev_null')
 assert len(states)==144 and len(p)==2304 and len(q)==3456
 ids=lambda r:(r['test'],r['H'],r['seed'],r['time'])
 assert set(map(ids,states))=={(test,h,str(seed),time) for test in ('rear','crawler') for h in ('5','8','12') for seed in range(3001,3009) for time in ('30','90','150')}
 volumes={ids(r):r for r in read('volumes')};extra={ids(r):r for r in read('external_loo')}
 data=defaultdict(list);times=defaultdict(list);bits=defaultdict(list)
 for s in states:
  key=ids(s);test,h,seed,time=key;n=8 if test=='rear' else 6
  b=[r for r in p if ids(r)==key];noise=[r for r in q if ids(r)==key]
  assert [int(r['index']) for r in b]==list(range(16)) and [int(r['index']) for r in noise]==list(range(24))
  for r in b+noise:assert float(r['torque'])==0 and int(r['checks'])==8*(int(h)+1)*(2 if 'theta' in r else 1)
  J=np.array([[float(s['w'+str(i+8*j)]) for i in range(n)] for j in range(4)])
  perm=[int(s['perm'+str(i)]) for i in range(n)]
  assert sorted(perm)==list(range(n)) and all(i!=j for i,j in enumerate(perm))
  c=np.array([float(s['cos']),float(s['sin']),.12*float(s['sin'])])
  V=[];Y=[]
  for r in b:
   v=np.array([float(r['v'+str(i)]) for i in range(n)])
   close(v@v,1)
   y=np.array([(float(r['p'+k])-float(r['m'+k]))/(2*.32) for k in 'xya'])
   V.append(v);Y.append(y)
   a=float(r['theta']);z=np.array([math.cos(a),math.sin(a),.12*math.sin(a)])
   for m,x in [('VectorJ',J[:3]@v),('Zero',np.zeros(3)),('ShuffledJ',J[:3]@v[np.argsort(perm)]),('Scalar',c*(J[3]@v)/(c@c))]:
    co=(x@y)/math.sqrt((x@x)*(y@y)) if (x@x)*(y@y)>0 else 0
    proj=(J[3]@v) if m=='Scalar' else x@z
    data[test,h,m].append((co,y,x,proj,y@z))
    times[test,h,m,seed,time].append(co)
  V=np.array(V);Y=np.array(Y);A=np.linalg.pinv(V)
  fit=A@Y;hat=V@fit
  loo=Y-(Y-hat)/(1-np.diag(V@A))[:,None]
  close(extra[key]['loo_cos'],np.mean([a@b/math.sqrt((a@a)*(b@b)) for a,b in zip(Y,loo)]))
  X=np.array([[float(r[k]) for k in ['x','y','yaw']] for r in noise])
  X-=X.mean(0)
  C=np.linalg.cholesky(X.T@X/23+np.eye(3)*1e-12)
  for k,j in [('D_online',J[:3]),('D_external',fit.T)]:
   l=np.linalg.svd(np.linalg.solve(C,j),compute_uv=False)
   d=sum(math.log2(1+.32**2*val*val/n) for val in l)/2
   close(volumes[key][k],d);bits[test,h,k].append(d)
 means=defaultdict(list)
 for r in read('seed_cosine'):
  k=(r['test'],r['H'],r['method'],r['seed'])
  a=[]
  for tm in ['30','90','150']:
   v=stats.mean(times[k+(tm,)]);close(r['t'+tm],v);a.append(v)
  close(r['cosine'],stats.mean(a));means[k[:3]].append((k[3],stats.mean(a)))
 for r in read('accuracy'):
  a=data[r['test'],r['H'],r['method']];assert len(a)==384
  co,y,x,z,t=map(np.array,zip(*a));err=((x-y)**2).sum()
  close(r['R2'],1-err/np.sum((y-y.mean(0))**2));close(r['RMSE'],math.sqrt(err/y.size));close(r['cosine'],co.mean())
  close(r['projected_RMSE'],math.sqrt(np.mean((t-z)**2)));close(r['sign_hit'],np.mean(t*z>0))
  assert int(r['abstain'])==sum(z==0)
 assert len(read('direction_gate'))==6
 for r in read('direction_gate'):
  k=(r['test'],r['H'])
  v,sh=([t for _,t in sorted(means[k+(m,)])] for m in ('VectorJ','ShuffledJ'))
  assert len(v)==len(sh)==8
  diff=np.subtract(v,sh)
  close(r['cosine'],stats.mean(v));close(r['advantage'],stats.mean(diff))
  close(r['p_zero'],sign_test(v));close(r['p_shuffle'],sign_test(diff))
  close(r['online'],stats.mean(bits[k+('D_online',)]));close(r['external'],stats.mean(bits[k+('D_external',)]))
  assert stats.mean(v)<.15 and r['passed']=='False'
 return sum(int(r['checks']) for r in p+q)
def check_behavior():
 dev=read('dev');lives=read('lives');ts=read('dev_timing')
 key=lambda r:(r['test'],r['H'],r['seed'])
 assert len(dev)==1344 and len(lives)==len(ts)==96 and len(set(map(key,lives)))==96
 tr={key(r):r for r in read('replay_trace') if r['start']=='300'}
 late=[]
 for d in lives:
  rr=[r for r in dev if key(r)==key(d)];a=[r for r in rr if r['branch']=='live']
  assert [int(r['start']) for r in a]==list(range(0,330,30))
  assert all(int(r['arm'])==2 and int(r['profile'])==7 for r in rr)
  for r in rr:
   mask={'rear':160,'front':10,'gain':0,'crawler':40}[r['test']] if 60<=int(r['start'])<300 else 0
   assert int(r['mask'])==mask and int(r['checks'])==6000*mask.bit_count()
   assert float(r['torque'])==float(r['silent_max'])==0
   assert int(r['writes'])==(int(r['active']) if r['branch']=='live' else 0)
   assert int(r['changes'])<=int(r['writes'])
   if int(r['start'])<60:assert all(int(r[k])==0 for k in ['opened','active','writes','changes','diff'])
  t,=[r for r in ts if key(r)==key(d)]
  assert int(t['n_active'])==sum(int(r['active']) for r in a)
  close(t['p99_ms'],d['p99_ms']);assert float(t['p99_ms'])<.2
  up=all(float(r['low'])>0 for r in a)
  assert int(d['full'])==int(d['through'])==up and int(d['end'])==(float(a[-1]['end_up'])>0)
  close(d['injured_pct'],sum(int(r['active']) for r in a[2:10])/120)
  assert d['last_ms']==a[-1]['last_ms']==tr[key(d)]['last_ms']
  if int(d['last_ms'])>200 and up:late.append(tr[key(d)])
  p=[r for r in rr if r['branch']=='P'];z,=[r for r in rr if r['branch']=='Z']
  v=[float(r['sum_v'])*1000/1500 for r in p]
  close(d['P'],v[-1]);close(d['Z'],float(z['sum_v'])/1.5);close(d['PZ'],v[-1]-float(d['Z']))
  ok=[int(up and speed>=40 and float(r['low'])>0 and int(r['caps'])>0) for r,speed in zip(p,v)]
  assert ok[-1]==int(d['success'])
  if d['test']=='rear':
   dates=[30,60,90,150,210]
   assert ok==[int(d['p'+str(u)]) for u in dates]
   assert int(d['T'])==min([dates[i] for i in range(4) if ok[i]*ok[i+1]]+[240])
 for r in read('behavior'):
  a=[s for s in lives if key(s)[:2]==(r['test'],r['H'])]
  assert len(a)==8 and sum(int(s['success']) for s in a)==int(r['success'])
  x=[float(s['PZ']) for s in a];margin=2.36462425159*stats.stdev(x)/math.sqrt(8)
  close(r['PZ'],stats.mean(x));close(r['lo'],stats.mean(x)-margin);close(r['hi'],stats.mean(x)+margin)
 for r in read('repair'):
  delays=[int(s['last_ms']) for s in lives if key(s)[:2]==(r['test'],r['H']) and (r['scope']=='all' or int(s[r['scope']]))]
  assert (int(r['n']),int(r['late']),int(r['worst']))==(len(delays),sum(x>200 for x in delays),max(delays))
 assert len(late)==15 and all(int(r['reopens'])==0 and int(r['expression_returns'])==0 and int(r['first_closed_ms']) in [-1,int(r['last_ms'])] for r in late)
 return dict(late_full=len(late),fit_count=sum(int(r['fit_count']) for r in tr.values()),worst_p99_ms=max(float(r['p99_ms']) for r in ts),torque_checks=sum(int(r['checks']) for r in dev))
def calibration():
 rows=sum((read(f) for f in ('cal','cal2','cal3')),[])
 assert len(rows)==10*32*11
 choices=[]
 for row in read('calibration'):
  p=row['profile']
  rr=[r for r in rows if r['profile']==p]
  assert all(r['arm']=='6' and int(r['writes'])==int(r['changes'])==0 for r in rr)
  end=[int(r['last_ms']) for r in rr if int(r['start'])==300 and float(r['end_up'])>0]
  gain=[sum(int(r['active']) for r in rr if r['test']=='gain' and int(r['seed'])==i and 60<=int(r['start'])<300)/120 for i in range(3001,3009)]
  false=sum(int(r['opened']) for r in rr if int(r['start'])<60)
  close(row['min_gain'],min(gain));close(row['max_end'],max(end))
  assert int(row['health'])+int(row['storm'])==false
  if not false and max(end)<=200 and min(gain)>=50:choices.append((min(gain),p))
 assert max(choices)[1]=='7'
def native():
 raw={}
 for typ,s in [('', ''),('!','_state'),('+','_branches'),('~','_null')]:
  raw[typ]=Counter(Path('results/dev'+s+'.csv').read_text().splitlines()[1:])
 for h in [5,8,12]:
  for test in [0,1,2,3]:
   for line in run.evaluate(test,2,7,h,1):
    k=line[0] if line[1]==',' else ''
    if k=='@':continue
    r=line[2:] if k else line
    assert raw[k][r]>0;raw[k][r]-=1
 assert all(not any(a.values()) for a in raw.values())
 from trace import trace
 assert trace()==Path('results/replay_trace.csv').read_text()
def main():
 create=sys.argv[1:]==['--record'] and not Path('checksums.sha256').exists()
 if not create:run.check('checksums')
 for f in ['initial','inputs','dev','raw','cal']:run.check(f)
 assert Path('LOCK.md').read_bytes().startswith(Path('LOCK.dev.md').read_bytes()) and Path('LOCK.dev.md').read_bytes().startswith(Path('LOCK.initial.md').read_bytes())
 summary=json.loads(Path('results/summary.json').read_text());decision=json.loads(Path('results/decision.json').read_text())
 assert summary['dev']==decision and not decision['pass'] and decision['selected'] is None
 assert summary['blind']==dict(opened=False,n=0,mcnemar=None,holm=None)
 calibration();a=check_behavior();a['torque_checks']+=check_directions()
 assert all(not r['direction'] and not r['safety_activity'] for r in decision['windows'])
 assert sum(p.stat().st_size for p in Path('.').rglob('*') if p.is_file())<100000000
 native()
 a.update(audit='PASS',science='STOP_GATE_1',dev_lives=96,replayed_lives=96,trace_without_scalar_shadow=96,paired_directions=2304,null_repeats=3456,torque_max=0,silent_max=0,blind_n=0,holm='not applicable, no blind contrasts',return_code=2)
 path=Path('results/audit.json')
 if create:path.write_text(json.dumps(a,indent=2)+'\n')
 else:assert json.loads(path.read_text())==a
 print(json.dumps(a))
 return 2
if __name__=='__main__':sys.exit(main())
