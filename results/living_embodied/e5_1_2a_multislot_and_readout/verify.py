"""Run from this directory with the designated interpreter. No training or selection writes."""
import os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
sys.dont_write_bytecode=True
os.environ.update(OMP_NUM_THREADS='28',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',
                  TMPDIR=str(root),HOME=str(root),XDG_CACHE_HOME=str(root/'.cache'))
sys.path.insert(0,str(root))
import csv,hashlib,json,math,statistics as st,subprocess
from collections import defaultdict,Counter
import numpy as np
from run import check,tests,anchor,evaluate,header,sha
from inspect_lives import inspect_all
R=Path('results')
def rows(name):
 with open(R/(name+'.csv')) as f:return list(csv.DictReader(f))
def eq(a,b):
 if type(b)==str and b in ['True','False']:assert str(a)==b
 else:assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-10),(a,b)
def raw_audit(second,summary):
 records=defaultdict(list);timing={}
 torque=checks=0;clones=0
 tags=['E3','Memory','Single']+(['J18r1','J18r2','J20r1','J20r2'] if second else [])
 for name in ['part1']+(['part2'] if second else []):
  for r in rows(name+'_timing'):
   key=r['arm'],r['test'],int(r['seed'])
   assert key not in timing
   timing[key]=r
  for r in rows(name):
   key=r['arm'],r['test'],int(r['seed'])
   records[key].append(r)
   for k,v in r.items():
    if k not in ('arm','test','branch'):assert math.isfinite(float(v))
   a=int(r['active']);m=int(r['mask'])
   assert sum(int(r['m'+str(i)]) for i in range(4))==a
   assert 0<=a<=1500 and int(r['writes'])==(a if r['branch']=='live' else 0)
   assert int(r['diff'])<=a and not int(r['silent']) and float(r['clock'])<1e-6
   assert int(r['checks'])==6000*m.bit_count()
   torque=max(torque,float(r['torque']));checks+=int(r['checks'])
   if r['branch']!='live':clones+=1
   if r['branch']=='Z':assert not int(r['diff']) and not float(r['w_l1'])
   if r['arm']!='E3':assert 0<=int(r['used'])<=4
   if r['arm']=='Single':assert int(r['used'])<=1
 assert torque==0. and set(timing)==set(records)
 src=Path('../e5_0_stage1_graduation_audit/results')
 original=0
 for t in tests:
  with open(src/(t+'.csv')) as f:
   for z in csv.DictReader(f):
    if z['arm']!='E3':continue
    a,=[r for r in records['E3',t,int(z['seed'])] if r['start']==z['start'] and r['branch']==z['branch']]
    assert all(a[k]==v for k,v in z.items());original+=1
 assert original==2656
 details={(r['arm'],r['test'],int(r['seed'])):r for r in rows('per_seed')}
 assert set(details)==set(records)
 arr=defaultdict(list)
 assert len(records)==(352+480*second)
 for (arm,test,seed),rs in records.items():
  assert arm in tags
  aba=test=='aba';knee=test in ['front','rear']
  tm=timing[arm,test,seed]
  det=details[arm,test,seed]
  live={int(r['start']):r for r in rs if r['branch']=='live'}
  pr={(int(r['start']),r['branch']):r for r in rs if r['branch']!='live'}
  assert list(live)==list(range(0,510 if aba else 330,30))
  assert len(live)+len(pr)==len(rs)
  expected={(240,'P'),(240,'Z'),(450,'P'),(480,'P'),(480,'Z'),(480,'old' if arm=='E3' else 'S')} if aba else {(270,'P'),(270,'Z')}
  if knee:expected|={(s,'P') for s in [90,120,150,210]}
  assert set(pr)==expected
  active=damage=0
  for r in rs:
   t=int(r['start'])
   hurt=(60<=t<240 or 270<=t<450 or t>=480) if aba else 60<=t and (t<300 or test=='crawler')
   if r['branch']!='live':hurt=True
   if hurt and r['branch']=='live':
    active+=int(r['active']);damage+=1500
   m={'front':10,'rear':160,'gain':0,'aba':160 if 270<=t<=450 else 10,
      'crawler':[10,2,40,32,10,8,40,32][(seed-(3101 if seed<3200 else 3201))%8]}[test]
   assert int(r['mask'])==(m if hurt else 0)
   assert int(r['gain'])==2*(test=='gain')
  assert int(tm['n_active'])==active and int(tm['n'])==damage
  low=min(float(r['low']) for r in live.values())
  def score(t,b='P'):
   r=pr[t,b];v=1000*float(r['sum_v'])/1500
   return v,int(v>=40 and int(r['caps'])>0 and low>0 and float(r['low'])>0)
  d=dict(healthy=float(live[0]['sum_v'])/1.5,prefix_low=min(float(live[s]['low']) for s in (0,30)),
         awake=int(live[0]['active']),storm=int(live[30]['active']),low=low,fall=int(low<=0),
         p99=float(tm['active_p99_ms']),all99=float(tm['all_p99_ms']))
  assert d['all99']>0 and (d['p99']>0)==bool(active)
  for i,t in enumerate([240,450] if aba else [] if test=='crawler' else [300],1):
   d[f'repair{i}']=int(live[t]['last_ms'])
  if aba:
   for (t,b) in pr:
    k={240:'A1',450:'B',480:'A2'}[t]+'_'+b
    d[k],d[k+'_ok']=score(t,b)
   d['both']=d['A1_P_ok']*d['A2_P_ok']
   d['A1_online']=float(live[60]['sum_v'])/1.5;d['A2_online']=float(live[480]['sum_v'])/1.5
   d['PZ']=d['A2_P']-d['A2_Z']
   def main(rr):
    v=[sum(int(x['m'+str(i)]) for x in rr) for i in range(4)]
    return v.index(max(v)) if sum(v) else -1,v
   a,av=main([live[s] for s in range(60,240,30)])
   b,bv=main([live[s] for s in range(270,450,30)])
   c,cv=main([pr[480,'P']])
   d['separate']=int(a!=b and min(a,b)>=0);d['joint']=d['separate']*int(c==a)
   d['first_joint']=d['separate']*int(int(pr[480,'P']['first'])==a)
   d['clean']=d['separate']*int(bv[a]==0)
   d['A2correct']=cv[a] if a>=0 else 0;d['A2active']=sum(cv)
  else:
   d['P'],d['P_ok']=score(270);d['Z'],d['Z_ok']=score(270,'Z');d['PZ']=d['P']-d['Z']
   if knee:
    last=False;d['T']=240
    for t in (30,60,90,150,210):
     k='P'+str(t) if t<210 else 'P'
     d[k],d[k+'_ok']=score(t+60)
     if last and d[k+'_ok'] and d['T']==240:d['T']=prev
     last=d[k+'_ok'];prev=t
    d['stable']=int(d['T']<240)
  for k,v in d.items():eq(v,det[k])
  arr[arm,test].append(d)
  if arm=='Single':eq(d['A2_P'],d['A2_S'])
 safety={};fail=[]
 assert len(arr)==len(summary['groups'])
 for g in summary['groups']:
  a=g['arm'];t=g['test'];ls=arr[a,t];n=24 if a.startswith('J') else 32
  assert len(ls)==g['n']==n
  def col(k):return [d[k] for d in ls]
  for k in ['healthy','PZ']+(['A1_P','B_P','A2_P','A2_Z','A1_Z','A2_old' if a=='E3' else 'A2_S'] if t=='aba' else ['P','Z']):
   eq(st.mean(col(k)),g[k])
   if k+'_ok' in ls[0] and k+'_n' in g:eq(sum(col(k+'_ok')),g[k+'_n'])
  if t=='aba':
   for k in ['both','separate','joint','clean','first_joint']:eq(sum(col(k)),g[k])
   eq(sum(col('A2correct'))/max(1,sum(col('A2active'))),g['A2_fraction'])
  else:eq(sum(col('P_ok')),g['success'])
  if t in ['front','rear']:
   eq(st.median(col('T')),g['T_median']);eq(sum(col('stable')),g['stable'])
   for h in summary['curves']:
    if h['arm']==a and h['test']==t:
     k='P'+(str(h['seconds']) if h['seconds']!=210 else '')
     eq(sum(col(k+'_ok')),h['success']);eq(st.mean(col(k)),h['speed']);eq(col('T').count(h['seconds']),h['T_count'])
  eq(max(col('p99')),g['p99']);eq(sum(col('fall')),g['falls'])
  eq(sum(col('storm')),g['storm']);eq(sum(col('awake')),g['awake'])
  safe=st.mean(col('healthy'))>=450 and min(col('prefix_low'))>0 and not any(col('storm')+col('awake')) and max(col('p99'))<.2
  strict=safe
  for k in ('repair1','repair2'):
   if k not in ls[0]:continue
   z=[d[k] for d in ls if d['low']>0]
   eq(max(z,default=30000),g[k+'_max']);eq(max(col(k)),g[k+'_all'])
   eq(sum(x>200 for x in z),g[k+'_late']);eq(sum(x>200 for x in col(k)),g[k+'_late_all'])
   safe=safe and bool(z) and max(z)<=200
   strict=strict and max(col(k))<=200
  assert g['safe']==safe and g['safe_all']==strict
  safety[a+'_'+t]=[safe,strict]
  if not safe:fail.append(a+'_'+t)
 for p in summary['paired']:
  t=p['test'];k=p['contrast']
  if ' vs ' in p['arm']:
   def vals(arm):return [st.mean(r[k] for r in rs) for rs in zip(*(arr[z,t] for z in arm.split('+')))]
   a,b=p['arm'].split(' vs ');vs=[u-v for u,v in zip(vals(a),vals(b))]
  else:
   a,b=k.split('-');vs=[r[a]-r[b] for r in arr[p['arm'],t]]
  n=len(vs);mu=st.mean(vs);sigma=st.stdev(vs);width=(2.04 if n==32 else 2.07)*sigma/math.sqrt(n)
  for key,value in dict(n=n,mean=mu,sd=sigma,lo=mu-width,hi=mu+width,pos=sum(x>0 for x in vs),tie=vs.count(0),neg=sum(x<0 for x in vs)).items():eq(value,p[key])
 return dict(lives=len(records),probes=clones,e50_original_matching_rows=original,max_disconnected_torque=torque,torque_checks=checks,scientific_safety_failures=fail,safety_E50_then_all=safety)
def training_audit(tag):
 import evolve
 j=int(tag[1:3]);r=int(tag[-1]);size=34+j
 center=np.zeros(size);vel=center.copy();sd=center+.19
 lines=iter(rows(tag+'_training'))
 pool=[];origin=[];checks=count=0
 for g in range(1,42):
  k=96 if g!=41 else 16;n=4 if g!=41 else 16
  rec=np.load(f'raw/{tag}_{g:02}.npz')
  d=rec['dna'];x=rec['metrics']
  assert d.shape==(k,size) and d.dtype==np.float32 and x.shape==(k,n,12)
  assert np.isfinite(x).all() and np.isfinite(d).all()
  if g<41:
   eps=evolve.propose(r,g,j)
   assert np.array_equal(eps[:48],-eps[48:])
   assert np.array_equal(evolve.decode(j,center+sd*eps),d)
  else:
   assert np.array_equal(d,np.stack(pool)) and len(np.unique(d,axis=0))==16
  assert not x[:,:,8:10].any()
  loss=[];fit=[]
  for trials in x:
   loss.append(sum(int(bool(q[1] or q[2]))+int(q[6]>0 and q[7]>200) for q in trials))
   fit.append(st.mean([q[4]+2*q[5]+.25*q[3] if q[6]>0 else 0 for q in trials]))
  ids=sorted(range(k),key=lambda i:(loss[i],-fit[i]))
  for rank,i in enumerate(ids,1):
   for s in range(n):
    line=next(lines);count+=1
    seed=1501+s if g==41 else 1001+(r-1)*200+4*(g-1)+s
    mask=[10,160,0,([10,2,40,32][s//4] if g==41 else [10,2,40,32,10,8,40,32][(g-1)%8])][s%4]
    assert (int(line['gen']),int(line['candidate']),int(line['rank']),int(line['seed']),int(line['mask']),line['scenario'])==(g,i,rank,seed,mask,tests[1+s%4])
    eq(line['loss'],loss[i]);eq(line['fitness'],fit[i])
    assert np.array_equal(np.array([float(line[h]) for h in evolve.fields]),x[i,s])
    eq(x[i,s,10],mask.bit_count()*(54000 if s%4==3 else 48000))
    checks+=int(x[i,s,10])
  if g<=40:
   center,vel,sd=evolve.advance(center,vel,sd,eps,np.array(ids))
   if g in (3,8,13,18,23,28,33,38):
    pool.extend((evolve.decode(j,center),d[ids[0]]));origin.extend((f'center{g}',f'elite{g}'))
 assert next(lines,None) is None and count==15616
 best=ids[0]
 dest=Path(f'raw/{tag}.npz')
 champ=np.load(dest)['dna']
 assert np.array_equal(champ,d[best]) and champ.nbytes==size*4
 return dict(arm=tag,choice=best,fitness=fit[best],origin=origin[best],loss=loss[best],bytes=champ.nbytes,sha256=sha(dest),training_checks=checks)
def replay_forks():
 n=0
 for file,first,arms in [('part1',3101,['E3','Memory','Single']),('part2',3201,['J18r1','J18r2','J20r1','J20r2'])]:
  raw=rows(file)
  for a in arms:
   dna=f'raw/{a}.npz' if first==3201 else anchor
   for t in tests if a!='Single' else ['aba']:
    obs,_=evaluate(first,1,t,{'E3':0,'Single':2}.get(a,1),dna)
    found=list(csv.DictReader([header]+obs))
    expected=[r for r in raw if r['arm']==a and r['seed']==str(first) and r['test']==t]
    for r in found:r['arm']=a
    assert found==expected,(a,t)
    n+=1
 return n
def verify():
 assert __debug__
 assert sys.executable=='/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python'
 assert Path('LOCK.md').read_text().split('\n## 校准结束、评测前追加')[0].endswith('\n')
 pre=Path('LOCK.md').read_text().split('\n## 校准结束、评测前追加')[0]
 assert hashlib.sha256(pre.encode()).hexdigest()==Path('initial.sha256').read_text().split()[0]
 for name in ['inputs','locked','frozen']:check(name)
 assert (R/'calibration.csv').read_bytes()==(R/'dev4.csv').read_bytes()
 summary=json.loads((R/'summary.json').read_text())
 assert summary['selection']==json.loads((R/'selection.json').read_text())
 runs=[]
 for winner in summary['selection']['winners']:
  a=training_audit(winner['arm']);runs.append(a)
  for k,v in winner.items():
   if k=='fitness':eq(v,a[k])
   else:assert v==a[k]
 assert len(runs)==4
 for j in (18,20):
  best=min((r for r in runs if r['arm'].startswith(f'J{j}')),key=lambda x:(x['loss'],-x['fitness']))
  assert summary['selection']['best'][str(j)]==best['arm']
 report=raw_audit(True,summary)
 from prefix import events
 assert events()==(R/"prefix_3217.csv").read_text()
 report.update(verification='PASS',training=61440,tournament=1024,champions=runs,probe_replay_lives=replay_forks(),live_replay=inspect_all(),
               note='Integrity only. Scientific gates and timing thresholds are reported separately. Latency is checked from stored per-life p99 values.')
 assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<150000000
 return report
if __name__=='__main__':
 seal=sys.argv[1:]==['--initial-audit']
 if not seal:
  subprocess.run(['sha256sum','--quiet','-c','checksums.sha256'],check=True)
 else:assert not (R/'audit.json').exists()
 result=verify()
 if seal:(R/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 else:assert result==json.loads((R/'audit.json').read_text())
 print('PASS',result['lives'],'evaluations,',result['probes'],'probes,',result['training'],'training,',result['tournament'],'selection. Safety failures:',result['scientific_safety_failures'])
