#!/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
import sys,os
sys.dont_write_bytecode=True
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
for key,val in dict(TMPDIR=str(Path('tmp').resolve()),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='28',PYTHONDONTWRITEBYTECODE='1').items():os.environ[key]=val
if not __debug__:raise RuntimeError('assertions required')
import subprocess,tempfile,hashlib,math,itertools,statistics,json
import numpy as np
from validate import rows,index,near,preflight,permute
from run import check,arms,tests
from scipy.stats import t as student
def avg(a,k):return statistics.mean(float(r[k]) for r in a)
def total(a,k):return sum(float(r[k]) for r in a)
def matrix(a,keys):return np.array([[float(r[k]) for k in keys] for r in a])
def compare(r,**values):
 for k,v in values.items():
  if isinstance(v,str):assert str(r[k])==v,(r[k],k,v)
  else:near(r[k],v)
def unique(a,keys):
 d=index(a,keys)
 assert len(d)==len(a)
 return {k:v[0] for k,v in d.items()}
def diagnostics(files,formal):
 prefix='blind_' if formal else ''
 states=unique(rows(prefix+'states'),'test profile H seed time')
 details=unique(rows(prefix+'directions'),'test profile H seed time index')
 seeds=unique(rows('blind_cosine' if formal else 'seed_cosine'),'test profile H seed')
 count=0;checks=0
 for f in files:
  if not Path('results/'+f+'_state.csv').exists():continue
  keys='test profile H seed time'
  b=index(rows(f+'_branches'),keys);q=index(rows(f+'_null'),keys)
  records=unique(rows(f+'_state'),keys)
  assert set(records)==set(b)==set(q)
  for k,r in records.items():
   t,p,h,s,ts=k;n=8 if t=='rear' else 6
   a=.64 if int(p)&2 else .32
   assert t in ['rear','crawler'] and int(ts) in [30,90,150] and r['arm']=='2'
   assert 0<=int(r['ctx'])<(4 if int(p)&1 else 1)
   for sample,m in [(b[k],2),(q[k],1)]:
    assert [int(x['index']) for x in sample]==list(range(16 if m==2 else 24))
    for v in sample:
     assert float(v['torque'])==0 and int(v['checks'])==8*m*(int(h)+1)
     checks+=int(v['checks'])
   v=matrix(b[k],['v'+str(i) for i in range(n)])
   assert np.max(abs(np.linalg.norm(v,axis=1)-1))<1e-12
   j=matrix([r],['w'+str(i) for i in range(24)]).reshape(3,8)[:,:n]
   perm=[int(r['perm'+str(i)]) for i in range(n)]
   assert sorted(perm)==list(range(n)) and all(i!=x for i,x in enumerate(perm))
   y=(matrix(b[k],['px','py','pa'])-matrix(b[k],['mx','my','ma']))/(2*a)
   w=np.linalg.pinv(v)@y;noise=matrix(q[k],['x','y','yaw'])
   noise-=noise.mean(axis=0)
   cov=noise.T@noise/23+1e-12*np.eye(3)
   def volume(m):
    singular=np.linalg.svd(np.linalg.solve(np.linalg.cholesky(cov),m)*a/math.sqrt(n),compute_uv=False)
    return .5*np.log2(1+singular**2).sum()
   angles=[]
   for i in range(16):
    mask=np.arange(16)!=i
    def cs(z):
     denom=math.hypot(*z)*math.hypot(*y[i])
     return z@y[i]/denom if denom else 0
    xyz=(cs(j@v[i]),cs(j[:,perm]@v[i]),cs(v[i]@np.linalg.lstsq(v[mask],y[mask],rcond=None)[0]))
    compare(details[k+(str(i),)],cos=xyz[0],shuffle=xyz[1],loo=xyz[2]);angles.append(xyz)
   x,y0,z=np.mean(angles,axis=0)
   compare(states[k],D=volume(w.T),online_D=volume(j),cos=x,shuffle=y0,loo=z,opened=int(r['gate']))
   count+=1
 assert count==len(states)==(192 if formal else 44*48) and len(details)==16*count
 assert len(seeds)*3==count
 for k,r in seeds.items():
  a=[states[k+(str(ts),)] for ts in (30,90,150)]
  for v in a:near(r['t'+v['time']],v['cos'])
  for fld in ('cos','shuffle','loo','D','online_D'):near(r[fld],avg(a,fld))
 return checks
def verify_lives(files,formal):
 ls=rows('lives' if formal else 'dev_lives')
 dest=unique(ls,'test arm profile H seed')
 checks=count=0;diff=torque=peak=normerr=0;streams={};num=0
 for f in files:
  keys='test arm profile H seed'
  timing=unique(rows(f+'_timing'),keys)
  batches=index(rows(f),keys)
  assert set(batches)==set(timing)
  for key,a in batches.items():
   test,aid,p,h,s=key;arm=arms[int(aid)]
   assert (6101<=int(s)<=6132 and p=='14' and h=='1') if formal else (3001<=int(s)<=3008 and aid=='2')
   r=dest[test,arm,p,h,s];live=[v for v in a if v['branch']=='live']
   assert [int(v['start']) for v in live]==list(range(0,330,30))
   for v in a:
    start=int(v['start']);mask={'rear':160,'crawler':40,'front':10,'gain':0}[test] if 60<=start<300 else 0
    assert int(v['mask'])==mask and int(v['checks'])==6000*mask.bit_count()
    assert int(v['changes'])<=int(v['writes'])<=int(v['active'])<=1500
    if v['branch']!='live':assert not any(int(v[k]) for k in ['changes','writes','fits','pulses'])
    if int(aid) in (6,7):assert int(v['writes'])==int(v['changes'])==int(v['fits'])==0
    if int(aid) in range(2,7):
     assert int(v['shortest'])>=int(h)+1 and int(v['pulses'])<=int(v['candidates'])
     assert int(v['candidates'])==1500//(int(h)+1)
     if formal and v['branch']=='live':
      k=(test,s,start);streams.setdefault(k,set()).add(v['stream']);num+=1
    checks+=int(v['checks']);diff=max(diff,float(v['silent_max']));torque=max(torque,float(v['torque']));normerr=max(normerr,float(v['normerr']))
   full=int(all(float(v['low'])>0 for v in live));last=live[-1]
   assert int(timing[key]['n_active'])==total(live,'active')
   peak=max(peak,float(timing[key]['p99_ms']))
   compare(r,full=full,through=full,end=int(float(last['end_up'])>0),injured=total(live[2:10],'active')/120,
     p99=float(timing[key]['p99_ms']),**{k:last[k] for k in ('last_ms','last_open','reopen','restart')},
     **{k:total(live[2:10],k) for k in ('residual','signal','raw','corrected','fits','pulses','changes')})
   for name,v in zip(['health','storm'],live):
    near(r[name],v['opened']);near(r[name+'_active'],v['active']);near(r[name+'_write'],v['writes'])
   if formal:
    probes={(int(v['start'])-60,v['branch']):v for v in a if v['branch']!='live'}
    times=[30,60,90,150,210] if test=='rear' else [210]
    assert len(probes)==len(times)+1+2*(aid=='3')
    ok=[]
    for tm in times:
     v=probes[tm,'P'];ok.append(int(full and float(v['low'])>0 and int(v['caps']) and float(v['sum_v'])/1500>=.04))
     if test=='rear':near(r['p'+str(tm)],ok[-1])
    if test=='rear':
     first=next((times[i] for i in range(4) if ok[i:i+2]==[1,1]),240);near(first,r['T'])
    near(ok[-1],r['success'])
    for (tm,branch),v in probes.items():
     if tm==210:near(r[branch],float(v['sum_v'])*1000/1500)
    near(r['PZ'],float(r['P'])-float(r['Z']))
   count+=1
 assert count==len(ls)==(1024 if formal else 1408)
 assert diff==torque==0 and normerr<1e-6 and peak<.2
 if formal:assert num==7040 and len(streams)==1408 and all(len(v)==1 for v in streams.values())
 return dict(lives=count,checks=checks+diagnostics(files,formal),silent=diff,torque=torque,p99=peak,normerr=normerr,stream_blocks=len(streams))
def ci(v):
 v=list(v)
 radius=student.isf(.025,len(v)-1)*statistics.stdev(v)/math.sqrt(len(v))
 return statistics.mean(v)-radius,statistics.mean(v)+radius
def stats():
 summary=json.loads(Path('results/summary.json').read_text())
 assert summary['decision']==preflight()
 for formal in [False,True]:
  l=rows('lives' if formal else 'dev_lives')
  groups=index(l,'test arm profile H')
  risk=rows('repair' if formal else 'dev_repair')
  assert len(risk)==4*len(groups)
  for r in risk:
   a=[x for x in groups[r['test'],r['arm'],r['profile'],r['H']] if int(x[r['scope']])]
   compare(r,n=len(a),reopen=total(a,'reopen'),restart=total(a,'restart'))
   for f in ['last_ms','last_open']:
    near(r['late_'+f],sum(int(x[f])>200 for x in a))
    if a:near(r[f],max(int(x[f]) for x in a))
    else:assert r[f]==''
  byseed=index(rows('blind_cosine' if formal else 'seed_cosine'),'test profile H')
  for r in rows('blind_D' if formal else 'direction_gate'):
   k=(r['test'],r.get('profile','14'),r.get('H','1'))
   a=byseed[k];life=groups[k[0],'VectorJ',*k[1:]]
   assert len(life)==len(a)==(32 if formal else 8)
   for f in ['cos','shuffle','loo','D','online_D']+([] if formal else ['t30','t90','t150']):near(r[f],avg(a,f))
   compare(r,ratio=math.sqrt(total(life,'residual')/total(life,'signal')),baseline=math.sqrt(total(life,'corrected')/total(life,'raw')),fits=total(life,'fits'))
   if not formal:
    d=[float(x['cos']) for x in a];e=[x-float(y['shuffle']) for x,y in zip(d,a)]
    compare(r,p0=permute(d),ps=permute(e))
    assert (r['direction']=='True')==(sum(d)>.2*8 and sum(e)>0 and max(permute(d),permute(e))<=.05)
 by=index(l,'test arm')
 assert len(by)==32
 for r in rows('behavior'):
  a=by[r['test'],r['arm']];assert len(a)==32
  for k in 'full success health storm health_active storm_active health_write storm_write reopen restart'.split():near(r[k],total(a,k))
  for k in 'P Z PZ injured pulses fits'.split():near(r[k],avg(a,k))
  lo,hi=ci(float(x['PZ']) for x in a)
  compare(r,lo=lo,hi=hi,min_active=min(float(x['injured']) for x in a),p99=max(float(x['p99']) for x in a),silent=0,torque=0)
  if r['arm']=='VectorJ+Inv':
   d=[float(x['P'])-float(x['W']) for x in a];lo,hi=ci(d)
   compare(r,W=avg(a,'W'),BaseRead=avg(a,'BaseRead'),inv=statistics.mean(d),inv_lo=lo,inv_hi=hi)
 for r in rows('curve'):
  a=by['rear',r['arm']]
  for k in 'p30 p60 p90 p150 p210'.split():near(r[k],total(a,k))
  compare(r,mean_T=avg(a,'T'),median_T=statistics.median(int(x['T']) for x in a),achieved=sum(int(x['T'])<240 for x in a))
 c=unique(rows('comparisons'),'test arm other')
 assert set(c)==set(itertools.product(tests,arms[2:4],arms[:2]+arms[4:6]))
 for (t,x,y),r in c.items():
  first=unique(by[t,x],'seed');second=unique(by[t,y],'seed')
  delta=[int(v['success'])-int(second[k]['success']) for k,v in first.items()]
  w,b=delta.count(1),delta.count(-1)
  p=min(1,2*sum(math.comb(w+b,i) for i in range(min(w,b)+1))/2**(w+b))
  speeds=[float(v['P'])-float(second[k]['P']) for k,v in first.items()]
  lo,hi=ci(speeds)
  compare(r,p=p,wins=w,losses=b,lo=lo,hi=hi,delta=statistics.mean(speeds))
 p=np.array([float(r['p']) for r in c.values()])
 for r in c.values():
  q=min(1,max(u*np.sum(p>=u) for u in p if u<=float(r['p'])))
  near(q,r['holm']);assert (q<=.05)==(r['significant']=='True')
 for name,tab in [('behavior','behavior'),('comparisons','contrasts'),('curve','curve'),('repair','repair'),('blind_D','volume'),('screen','development'),('direction_gate','direction')]:
  data=summary[tab] if tab in ('development','direction') else summary['blind'][tab]
  assert len(data)==len(rows(name))
  for r,z in zip(rows(name),data):
   for k,v in z.items():
    if v is None:assert r[k]==''
    elif isinstance(v,(str,bool)):assert str(v)==r[k]
    else:near(v,r[k])
 return sum(r['significant']=='True' for r in c.values())
def rebuild():
 import shutil
 with tempfile.TemporaryDirectory(dir='tmp') as root:
  d=Path(root);(d/'tmp').mkdir()
  for f in [*Path('.').glob('*.hpp'),Path('stage.cpp'),Path('build.sh'),Path('env.sh')]:shutil.copyfile(f,d/f.name)
  subprocess.run(['bash','build.sh'],cwd=d,check=True)
  assert (d/'stage.so').read_bytes()==Path('stage.so').read_bytes()
def audit():
 for f in ('initial','inputs','aligned','raw','frozen','blind'):check(f)
 for name,root in [('dev','devsrc'),('cal','prealign'),('first','prealign')]:
  subprocess.run(['sha256sum','--quiet','-c','../'+name+'.sha256'],cwd=root,check=True)
 assert Path('LOCK.md').read_bytes().startswith(Path('LOCK.align.md').read_bytes())
 assert Path('LOCK.align.md').read_bytes().startswith(Path('LOCK.cal.md').read_bytes())
 assert Path('LOCK.cal.md').read_bytes().startswith(Path('LOCK.initial.md').read_bytes())
 assert sum(p.stat().st_size for p in Path('.').rglob('*') if p.is_file())<100000000
 assert preflight()['pass']
 dev=verify_lives([s+str(t) for s in ('dev','cal') for t in range(4)],False)
 exam=verify_lives(['exam'],True)
 sig=stats()
 return dict(audit='PASS',science='GATE_1_PASS_BLIND_COMPLETE_NO_SUPERIORITY_REPAIR_FAILURES',development=dev,blind=exam,
   comparisons=32,holm_significant=sig,native_replay_lives=dev['lives']+exam['lives'],native_replay='all non-timing fields and active counts',rebuild_identical=True,return_code=0)
def main():
 sealing=sys.argv[1:]==['--seal']
 check('evidence' if sealing else 'checksums')
 rebuild()
 if not preflight()['pass']:
  assert not list(Path('results').glob('exam*.csv'))
  verify_lives([s+str(t) for s in ('dev','cal') for t in range(4)],False)
  from replay import run
  assert run()[0]==1408
  return 2
 actual=audit()
 if sealing:
  from replay import run
  n,worst=run()
  assert n==actual['native_replay_lives']
  check('evidence')
  print('PASS',n,'native lives, replay max active p99 ms',worst)
  with open('results/audit.json','x') as f:json.dump(actual,f,indent=2);f.write('\n')
  return 0
 assert actual==json.loads(Path('results/audit.json').read_text())
 print('Independent statistics and rebuild PASS. Replaying all final lives.',flush=True)
 from replay import run
 n,worst=run()
 assert n==actual['native_replay_lives']
 check('checksums')
 print('PASS',n,'native lives, replay max active p99 ms',worst)
 return 0
if __name__=='__main__':sys.exit(main())
