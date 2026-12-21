"""Independent checks from generation arrays and 30 s branch rows. No reselection writes."""
from pathlib import Path
import os,sys
root=Path(__file__).resolve().parent
os.chdir(root)
sys.dont_write_bytecode=True
os.environ.update(OMP_NUM_THREADS='28',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',TMPDIR=str(root),XDG_CACHE_HOME=str(root/'.cache'))
sys.path.insert(0,str(root))
import csv,hashlib,json,math,statistics as st,subprocess
from collections import defaultdict
from fractions import Fraction
import numpy as np
from final_run import check,tests,anchor,evaluate,header,sha,transfer
from invariants import unit
from final_exam import models
R=Path('results')
def rows(name):
 with open(R/(name+'.csv')) as f:return list(csv.DictReader(f))
def eq(a,b):
 if isinstance(a,str) and a in ('True','False'):assert a==str(b)
 elif isinstance(b,str) and b in ('True','False'):assert str(a)==b
 else:assert math.isclose(float(a),float(b),rel_tol=2e-12,abs_tol=1e-10),(a,b)
def training():
 from final_evolve import propose,decode,advance,evaluate_train
 wins=[]
 checks=0;tr=0;sel=0;replays=0
 for r in [1,2]:
  label='S1_r'+str(r)
  c=np.zeros(52);v=c.copy();s=c+.19;pool=[];names=[]
  data=iter(rows(label+'_training'))
  for g in range(1,102):
   l=np.load(f'raw/{label}_{g:02}.npz')
   dna,x=l['dna'],l['metrics'];assert np.isfinite(x).all()
   if g<=100:
    eps=propose(r,g,18)
    assert np.array_equal(eps[:48],-eps[48:]) and np.array_equal(dna,decode(18,c+s*eps))
    tr+=384
   else:
    assert np.array_equal(dna,np.stack(pool))
    sel+=480
   pop,n=(96,4) if g<=100 else (20,24)
   assert x.shape==(pop,n,12) and dna.shape==(pop,52) and dna.dtype==np.float32
   loss=[];fit=[]
   config=[]
   for j in range(n):
    z=g-1 if g<=100 else j//4
    mask=[10,160,0,[10,2,40,32,10,8,40,32][z%8]][j%4]
    seed=1001+4*z+j if g<=100 else 1501+j
    config.append((seed,j%4,mask))
    assert np.all(x[:,j,10]==mask.bit_count()*48000)
    checks+=int(x[:,j,10].sum())
   for candidate in x:
    cost=0;score=[]
    for healthy,awake,storm,mid,pure,caps,low,delay,torque,silent,_,used in candidate:
     assert torque==silent==0 and 0<=used<=4
     cost+=int(awake+storm>0)+int(low>0 and delay>200)
     score.append((.35*mid+.65*(pure+2*caps)) if low>0 else 0.)
    loss.append(cost);fit.append(float(np.mean(score)))
   order=sorted(range(pop),key=lambda i:(loss[i],-fit[i],i))
   best=order[0]
   for pos,i in enumerate(order,1):
    for j,(seed,idx,m) in enumerate(config):
     q=next(data)
     assert [int(q[k]) for k in ('gen','candidate','seed','mask','rank','loss')]==[g,i,seed,m,pos,loss[i]]
     assert q['scenario']==tests[idx+1]
     eq(q['fitness'],fit[i])
     assert np.array_equal([float(q[k]) for k in 'healthy awake storm mid pure caps low delay torque silent checks used'.split()],x[i,j])
   if g in (1,101):
    repeat=evaluate_train(18,dna[best:best+1],config[:4])
    assert np.array_equal(repeat[0],x[best,:4]);replays+=4
   if g<=100:
    c,v,s=advance(c,v,s,eps,order)
    if g in [9,20,29,40,49,60,69,80,89,100]:
     pool.extend([decode(18,c),dna[best]])
     names.extend(['center'+str(g),'elite'+str(g)])
  assert next(data,None) is None
  path='raw/'+label+'.npz'
  assert np.array_equal(np.load(path)['dna'],dna[best])
  wins.append(dict(arm=label,choice=best,origin=names[best],fitness=fit[best],loss=loss[best],bytes=208,sha256=sha(path)))
 champion=min(wins,key=lambda w:(w['loss'],-w['fitness']))
 assert sha('raw/EvoDNA-S1.npz')==champion['sha256']
 assert json.loads((R/'selection.json').read_text())==dict(best=champion['arm'],winners=wins)
 assert tr==76800 and sel==960
 return dict(training=tr,selection=sel,training_replay=replays,training_checks=checks,champion=champion['arm'])
def key(r):return r['arm'],r['test'],int(r['seed'])
def raw(summary):
 groups=defaultdict(list);tm={key(x):x for x in rows('exam_timing')}
 details={key(x):x for x in rows('per_seed')}
 rep={(key(x),int(x['event'])):x for x in rows('repairs')}
 count=clones=torque=0
 for row in rows('exam'):
  groups[key(row)].append(row)
  for k,v in row.items():
   if k not in ('arm','test','branch'):assert math.isfinite(float(v))
  a=int(row['active'])
  assert 0<=a<=1500 and sum(int(row['m'+str(i)]) for i in range(4))==a
  assert int(row['writes'])==(a if row['branch']=='live' and row['arm'] not in ('Explore-Frozen','Frozen-Base') else 0)
  if row['branch']!='live':clones+=1
  if row['branch']=='Z' or row['arm'] in ('Explore-Frozen','Frozen-Base'):
   assert not float(row['w_l1'])
   if row['branch']!='live':assert not int(row['diff'])
  assert int(row['diff'])<=a and not int(row['silent']) and float(row['clock'])<1e-6
  assert int(row['checks'])==6000*int(row['mask']).bit_count()
  count+=int(row['checks']);torque=max(torque,float(row['torque']))
 assert torque==0 and set(groups)==set(tm)==set(details) and len(groups)==1152
 results={}
 for key0,rs in groups.items():
  a,t,s=key0
  assert 4101<=s<=4132
  life={int(x['start']):x for x in rs if x['branch']=='live'}
  probes={(int(x['start']),x['branch']):x for x in rs if x['branch']!='live'}
  aba=t=='aba';knee=t in ['front','rear']
  assert list(life)==list(range(0,510 if aba else 330,30)) and len(life)+len(probes)==len(rs)
  want={(240,'P'),(240,'Z'),(450,'P'),(480,'P'),(480,'Z'),(480,'old' if a=='E3' else 'S')} if aba else {(270,'P'),(270,'Z')}
  if knee:want|={(i,'P') for i in (90,120,150,210)}
  assert set(probes)==want
  active=damage=0
  for q in rs:
   h=int(q['start'])
   hurt=60<=h<300 if not aba else 60<=h<240 or 270<=h<450 or h==480 or q['branch']!='live'
   m={'aba':10 if h<=240 or h==480 else 160,'front':10,'rear':160,'gain':0,'crawler':[10,2,40,32,10,8,40,32][(s-4101)%8],'transfer':transfer_mask}[t]
   assert int(q['mask'])==(m if hurt else 0) and int(q['gain'])==(2 if t=='gain' else 0)
   if hurt and q['branch']=='live':active+=int(q['active']);damage+=1500
  assert active==int(tm[key0]['n_active']) and damage==int(tm[key0]['n'])
  assert (float(tm[key0]['active_p99_ms'])>0)==(active>0)
  d=details[key0]
  up=all(float(x['low'])>0 for x in life.values())
  z=dict(fall=int(not up),healthy=float(life[0]['sum_v'])/1.5,p99=float(tm[key0]['active_p99_ms']))
  for e,h in enumerate([240,450] if aba else [300],1):
   delay=int(life[h]['last_ms']);z['repair'+str(e)]=delay
   assert delay%20==0 and delay<=30000 and (delay==0)==(int(life[h]['active'])==0)
   eq(rep[key0,e]['delay_ms'],delay);eq(rep[key0,e]['late_upright'],int(up and delay>200))
   eq(rep[key0,e]['prefix_up'],int(all(float(life[t0]['low'])>0 for t0 in life if t0<=h)))
   eq(rep[key0,e]['window_up'],int(float(life[h]['low'])>0))
  for (h,b),q in probes.items():
   v=float(q['sum_v'])*1000/1500
   k={240:'A1',450:'B',480:'A2'}[h]+'_'+b if aba else b if h==270 else 'P'+str(h-60)
   z[k]=v;z[k+'_ok']=int(up and float(q['low'])>0 and v>=40 and int(q['caps'])>=1)
  if aba:
   def slot(q):
    w=[sum(int(x['m'+str(i)]) for x in q) for i in range(4)]
    return w.index(max(w)) if any(w) else -1
   u=slot([life[i] for i in range(60,240,30)]);v=slot([life[i] for i in range(270,450,30)])
   p=probes[480,'P']
   sep=u!=-1 and v!=-1 and u!=v
   z.update(A=u,B=v,A2=slot([p]),separate=int(sep),first_joint=int(sep and int(p['first'])==u),
            A1_online=float(life[60]['sum_v'])/1.5,A2_online=float(life[480]['sum_v'])/1.5,both=z['A1_P_ok']*z['A2_P_ok'])
  if knee:
   pts=[30,60,90,150,210];hits=[z['P'+str(h)+'_ok'] for h in pts[:-1]]+[z['P_ok']]
   z['T']=min([pts[i] for i in range(4) if hits[i]+hits[i+1]==2]+[240])
   z['stable']=int(z['T']<240)
  z['PZ']=z['A2_P']-z['A2_Z'] if aba else z['P']-z['Z']
  for k,x in z.items():eq(d[k],x)
  results[key0]=z
 for g in summary['repair_sensitivity']:
  l=[int(float(x['delay_ms'])) for x in rep.values() if x['arm']==g['arm'] and g['test'] in ('all',x['test']) and {'all':True,'life':not int(x['fall']),'window':int(x['window_up']),'prefix':int(x['prefix_up'])}[g['subset']]]
  assert (len(l),max(l,default=None),sum(x>200 for x in l))==(g['n'],g['max_ms'],g['late'])
 stats(results,summary)
 return dict(lives=len(groups),clones=clones,substep_checks=count,torque_max=torque,repair_events=len(rep))
def stats(results,summary):
 def values(a,t,k,condition=lambda s:True):
  return [results[a,t,s][k] for s in range(4101,4133) if condition(s)]
 assert len(summary['groups'])==len(summary['upright'])==36
 for scope in ('groups','upright','masks'):
  for g in summary[scope]:
   a,t=g['arm'],g['test']
   def col(k):
    return values(a,t,k,lambda s:(scope!='upright' or not results[a,t,s]['fall']) and (scope!='masks' or [10,2,40,32,10,8,40,32][(s-4101)%8]==g['mask']))
   p='A2_P' if t=='aba' else 'P'
   eq(g['n'],len(col(p)))
   if g['n']==0:continue
   eq(g['speed'],st.mean(col(p)));eq(g['median'],st.median(col(p)));eq(g['PZ'],st.mean(col('PZ')))
   eq(g['success'],sum(col(p+'_ok')))
   if t=='aba':
    for k in ('both','first_joint','separate'):eq(g[k],sum(col(k)))
   if t in ('front','rear'):
    eq(g['T_mean'],st.mean(col('T')));eq(g['T_median'],st.median(col('T')))
    eq(g['retained'],sum(x*y for x,y in zip(col('P150_ok'),col('P_ok'))))
    eq(g['stable'],sum(col('stable')))
   if scope=='groups':
    eq(g['healthy'],st.mean(col('healthy')));eq(g['p99'],max(col('p99')))
    for e in range(1,3 if t=='aba' else 2):
     h='repair'+str(e);x=[v for v,f in zip(col(h),col('fall')) if not f]
     eq(g[h+'_late'],sum(i>200 for i in x))
     if x:eq(g[h+'_max'],max(x))
 for a in summary['arms']:
  for n in (4,5):
   total=sum(all(results[a,t,s]['P_ok'] for t in tests[1:n+1]) for s in range(4101,4133))
   eq(summary['totals'][a]['all'+str(n)],total)
 for q in summary['pairs']:
  a,t=q['arm'],q['test'];label=q['contrast']
  if ' vs ' in label:
   k,b=label.split(' vs ');x=values(a,t,k);y=values(b,t,k)
  else:
   k,l=label.split('-');x=values(a,t,k);y=values(a,t,l)
  u=[i-j for i,j in zip(x,y)]
  m=st.mean(u);sd=st.stdev(u);h=2.04*sd/math.sqrt(32)
  for k,v in dict(mean=m,sd=sd,lo=m-h,hi=m+h,n=len(u),pos=sum(t>0 for t in u),neg=sum(t<0 for t in u),tie=u.count(0)).items():eq(q[k],v)
 ps=[]
 for b in ['E3','Explore-Frozen']:
  for t,k in [(t,'P_ok') for t in tests[1:]]+[('aba','A2_P_ok'),('front','stable'),('rear','stable')]:
   l=values('S1',t,k);r=values(b,t,k)
   dif=[i-j for i,j in zip(l,r)]
   w=dif.count(1);d=dif.count(-1)
   h=w+d
   exact=Fraction(sum(math.comb(h,i) for i in range(h+1) if abs(2*i-h)>=abs(w-d)),2**h)
   q,=[j for j in summary['primary'] if (j['test'],j['metric'],j['control'])==(t,k,b)]
   assert (sum(l),sum(r),w,d)==(q['S1'],q['baseline'],q['wins'],q['losses'])
   eq(q['p'],exact);ps.append((exact,q))
 assert len(summary['primary'])==len(ps)==16
 for p,q in ps:
  corr=min(1,max(v*sum(x>=v for x,_ in ps) for v,_ in ps if v<=p))
  eq(q['holm'],corr);assert q['significant']==(corr<=Fraction(1,20))
def replay():
 saved=defaultdict(list)
 for q in (R/'exam.csv').read_text().splitlines()[1:]:
  t,s,a,*_=q.split(',')
  if s=='4101':saved[a,t].append(q)
 n=0
 for a,mode,path in models():
  for t in tests:
   block,_=evaluate(4101,1,t,mode,path)
   c=[]
   for row in block:
    f=row.split(',');f[2]=a;c.append(','.join(f))
   assert c==saved[a,t],(a,t)
   n+=1
 return n
if __name__=='__main__':
 assert __debug__
 emit=sys.argv[1:]==['--emit']
 if not emit:check('checksums')
 for p in ('inputs','locked','exam','frozen','transfer','runtime','adapter','sources'):check(p)
 assert sha('LOCK.initial.md')==Path('initial.sha256').read_text().split()[0] and Path('LOCK.md').read_bytes().startswith(Path('LOCK.initial.md').read_bytes())
 assert sha('LOCK.md')==Path('locked.sha256').read_text().splitlines()[1].split()[0]
 xml,b,transfer_mask=transfer()
 assert transfer_mask==sum(1<<i for i in json.loads(Path(xml).with_name('masks.json').read_text())['hex12'])==170
 for f in [xml,b,str(Path(xml).with_name('masks.json'))]:
  subprocess.run(['grep','-Fxq',sha(f)+'  ./raw/'+Path(f).name,str(Path(xml).parent.parent/'checksums.sha256')],check=True)
 assert Path('native/engine.hpp').read_bytes()==Path('engine.hpp').read_bytes()
 assert Path('native/core.hpp').read_bytes().split(b'struct Latent')[1]==Path('core.hpp').read_bytes().split(b'struct Latent')[1]
 summary=json.loads((R/'summary.json').read_text())
 res=training()
 res.update(raw(summary))
 u=unit();assert summary['unit']==u
 res.update(invariants=u,paired=len(summary['pairs']),holm=16,replays=replay(),inactive_slot_byte_check=True,integrity='PASS',repair_sensitivity=summary["repair_sensitivity"][:4],scientific_gates=summary['gates'])
 if emit:(R/'audit.json').write_text(json.dumps(res,indent=2))
 else:assert json.loads((R/'audit.json').read_text())==res
 assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<150000000
 print(json.dumps(res),flush=True)
