"""Reconstruct lineage, decisions and statistics from archives. Replay independently of controller."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.update(HOME=str(ROOT),TMPDIR=str(ROOT/'tmp'),OPENBLAS_NUM_THREADS='1',OMP_DYNAMIC='false',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
import csv,json,hashlib,subprocess,ctypes as ct,statistics as st
import numpy as np
import protocol as native
assert __debug__
def read(name):
 with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def js(name):return json.loads(Path('results/'+name+'.json').read_text())
def eq(a,b):
 np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hard(r,k):
 return any(float(r[f])!=0 for f in ['healthy_awake','healthy_diff','healthy_writes','storm_awake','silent_diff','all_silent_diff','torque','pure_writes','nonfinite']) or float(r['p99_ms'])>=.2 or (k!='crawler' and not float(r['fall']) and float(r['return_ms'])>200)
def order(a,sc):
 parts=[];bad=[];falls=[]
 for life in a:
  bad.append(sum(hard(dict(zip(native.fields,r)),native.groups[k]) for r,(_,k,_) in zip(life,sc)))
  falls.append(sum(life[:,10]));p=[]
  for group in range(3):
   sub=life[np.array(sc)[:,1]==group]
   v=[min(0,r[6]) if r[10] else r[6] for r in sub]
   caps=sum(2*r[7]+.25*r[13] for r in sub if not r[10])
   p.append(.4*np.mean(v)+.4*st.median(v)+.2*np.quantile(v,.25)+caps/len(sub))
  parts.append(p)
 fit=np.mean(parts,1)
 ix=sorted(range(len(a)),key=lambda j:(bad[j],falls[j],-fit[j],j))
 return ix,bad,falls,fit,parts
def reconstruct(a,i,delay,limit=32,save=False):
 state=native.init(a);pool=[];tag=f'{a}_{i}'
 curves=read(f'curve_{tag}')
 elapsed=0;peak=0;centers=[];elites=[];peaks=[]
 for g in range(1,limit+1):
  import storage
  sec,h,old,hh,bad,fall,parts=storage.load(f'raw/{tag}_g{g:02}.bin')
  e,d=native.propose(i,g,state);sc=native.train(i,g)
  assert old==delay and hh[0]==storage.hasharr(d) and hh[4]==storage.hasharr(np.asarray(sc))
  assert np.isfinite(parts).all() and max(bad)<=4 and max(fall)<=4
  peak=max(peak,h);peaks.append(h)
  fit=np.mean(parts,1)
  ix=sorted(range(128),key=lambda j:(bad[j],fall[j],-fit[j],j));j=ix[0]
  assert hh[2]==storage.hasharr(d[j])
  row=curves[g-1];assert row['arm']==a
  eq([float(row[k]) for k in 'rep gen lives seconds elite feasible bad falls fit median_fit front mixed crawler'.split()],
   [i,g,g*512,sec,j,sum(int(b+z==0) for b,z in zip(bad,fall)),bad[j],fall[j],fit[j],np.median(fit),*parts[j]])
  state=native.advance(state,e,np.array(ix))
  assert hh[1]==storage.hasharr(*state)
  centers.append(native.center(state[0]));elites.append(d[j])
  if g in [1,5,10,14,19,23,28,32]:pool.extend([native.center(state[0]),d[j]])
  elapsed+=sec
 if limit<32:return elapsed,peak
 assert len(curves)==32
 dest=Path('raw/'+tag+'_archive.npz')
 if save and not dest.exists():
  np.savez_compressed(dest,center=centers,elite=elites,max_p99_ms=peaks)
 with np.load(dest) as record:
  for k,v in zip(['center','elite','max_p99_ms'],[centers,elites,peaks]):assert np.array_equal(record[k],v)
 with np.load(f'raw/{tag}_final.npz') as f:
  assert np.array_equal(pool,f['dna']) and np.array_equal(f['sc'],native.finals())
  res=read('conditions_'+tag);assert len(res)==256
  arr=np.zeros((16,16,28))
  for r in res:
   j=int(r['id']);k=int(r['seed'])-32001
   assert r['arm']==a and int(r['rep'])==i and r['group']==native.groups[f['sc'][k,1]] and int(r['mask'])==f['sc'][k,2]
   arr[j,k]=[float(r[x]) for x in native.fields]
  assert np.array_equal(arr,f['out'])
  ix,bad,falls,fit,parts=order(arr,f['sc'])
  finals=read('final_'+tag);assert len(finals)==16
  for rank,j in enumerate(ix):
   r=finals[rank];assert r['source']==['center','elite'][j%2]
   eq([float(r[k]) for k in 'id rank bad falls fit gen front mixed crawler'.split()],[j,rank+1,bad[j],falls[j],fit[j],native.slots[j//2],*parts[j]])
  j=ix[0]
  with np.load('raw/'+tag+'.npz') as chosen:
   assert np.array_equal(chosen['dna'],pool[j]) and chosen['id']==j and chosen['delay']==delay and chosen['dna'].nbytes==native.dims[a]*4
  return (bad[j],int(falls[j]),-float(fit[j]),i),elapsed,float(f['seconds']),max(peak,arr[:,:,15].max())
def cases(tag):
 out={}
 start,n=(2101,24) if tag=='main' else (2201,16)
 for r in read(tag):
  a=r['arm'];i=int(r['rep']);s=int(r['seed']);k=r['group'];j=native.groups.index(k)
  assert start<=s<start+n and int(r['mask'])==native.scenario(s,j,s-start)[2]
  m=out.setdefault((a,i,k),{});assert s not in m
  assert all(np.isfinite(float(x)) for key,x in r.items() if key not in ['arm','group'])
  assert float(r['clock_error'])<1e-6 and float(r['torque'])==0
  m[s]=r
 assert all(len(x)==n for x in out.values())
 return {key:[m[s] for s in sorted(m)] for key,m in out.items()}
def pure(r):return float(r['pure'])
def up(r):return float(r['fall'])==0
def adjusted(r):return pure(r) if up(r) else min(0,pure(r))
def success(r):return up(r) and pure(r)>=40 and float(r['pure_caps'])>=1
def low(r):return up(r) and float(r['pre'])>=30 and pure(r)<10
def teststats(blocks,arms,reps):
 totals=read('summary')
 assert len(totals)==sum(map(len,blocks.values()))
 for r in totals:
  k=r['group'];x=blocks[r['block']][r['arm'],int(r['rep']),k];v=list(map(pure,x))
  eq([float(r[j]) for j in 'n success mean median q25 q75 adjusted low unsafe falls'.split()],
   [len(x),sum(map(success,x)),st.mean(v),st.median(v),*np.quantile(v,[.25,.75]),st.mean(map(adjusted,x)),sum(map(low,x)),sum(hard(t,k) for t in x),sum(not up(t) for t in x)])
 pairs=read('paired')
 assert len(pairs)==len(arms)*(len(arms)-1)*9+len(arms)*12+len(blocks['confirm'])-3
 for r in pairs:
  z=blocks[r['block']];k=r['group']
  x,y=[z[r[j],int(r['rep'+j]),k] for j in ['X','Y']]
  d=[pure(u)-pure(v) for u,v in zip(x,y)]
  dn=sum(map(success,x))-sum(map(success,y))
  eq([float(r[j]) for j in 'n success_delta gained lost pp mean median positive adjusted low_delta'.split()],
   [len(x),dn,sum(success(u) and not success(v) for u,v in zip(x,y)),sum(success(v) and not success(u) for u,v in zip(x,y)),100*dn/len(d),st.mean(d),st.median(d),sum(v>0 for v in d),st.mean(map(adjusted,x))-st.mean(map(adjusted,y)),sum(map(low,x))-sum(map(low,y))])
 z=read('fork');assert len(z)==len(arms)*24
 for r in read('pz'):
  a=r['arm'];rows=[u for u in z if u['arm']==a];x=blocks['main'][a,reps[a],'front']
  d=[]
  for h,m in zip(rows,x):
   assert int(h['rep'])==reps[a] and h['seed']==m['seed'] and pure(m)==float(h['P']) and float(h['torque'])==0
   d.append(pure(m)-float(h['Z']));eq(float(h['diff']),d[-1])
  eq([float(r[j]) for j in 'n P Z mean median positive negative ties'.split()],[24,st.mean(map(pure,x)),st.mean(float(h['Z']) for h in rows),st.mean(d),st.median(d),sum(v>0 for v in d),sum(v<0 for v in d),d.count(0.)])
def decisions(data,arms,reps):
 def get(a,k='front'):return sum([data[a,i,k] for i in range(3)],[])
 def safe(a):return not any(hard(r,k) for k in native.groups for r in get(a,k))
 t=js('timing')
 for a in ['A','Atau']:
  assert t[a]['safe']==safe(a) and t[a]['success']==sum(map(success,get(a)))
  eq(st.median(map(pure,get(a))),t[a]['median'])
 delay=safe('Atau') and sum(map(success,get('Atau')))>=sum(map(success,get('A'))) and st.median(map(pure,get('Atau')))>=st.median(map(pure,get('A')))
 assert t['T']==('Atau' if delay else 'A')
 wins={}
 for r in read('verdicts'):
  a,b=r['X'],r['Y'];dn=[];dv=[]
  for i in range(3):
   x,y=data[a,i,'front'],data[b,i,'front']
   dn.append(sum(map(success,x))-sum(map(success,y)))
   dv.append(st.mean(pure(u)-pure(v) for u,v in zip(x,y)))
  other=[sum(map(success,get(a,k)))-sum(map(success,get(b,k))) for k in native.groups[1:]]
  dl=sum(map(low,get(a)))-sum(map(low,get(b)))
  win=safe(a) and sorted(dn)[1]>=3 and sorted(dv)[1]>=10 and min(other)>=-7 and dl<=0
  assert r['safe']==str(safe(a)) and r['win']==str(win)
  eq([float(r[k]) for k in 'dn0 dn1 dn2 dv0 dv1 dv2 median mixed crawler low'.split()],[*dn,*dv,st.median(dv),other[0]/72,other[1]/72,dl])
  wins[a,b]=win
 assert len(wins)==len(arms)*(len(arms)-1)
 assert ('C_iso' in arms)==wins['C','B']==js('iso_trigger')['win']
 champion='A'
 for a,b in zip(arms[1:],['A',t['T'],'B','B']):
  if wins[a,b] and wins[a,champion]:champion=a
 d=js('decision')
 assert champion==d['champion'] and reps[champion]==d['rep']
 assert sha('raw/champion.npz')==d['sha256']==sha(f'raw/{champion}_{reps[champion]}.npz')
 return champion
def replay(a,i,group,expected,seed=2101):
 k=native.groups.index(group);sc=[native.scenario(seed,k,seed-(2101 if seed<2201 else 2201))]
 with np.load(f'raw/{a}_{i}.npz') as f:
  data=native.weather(sc);out,tr=native.run(a,f['dna'],sc,bool(f['delay']),trace=True,fork=k==0,data=data)
  delayed=bool(f['delay'])
 r=out[0,0];n=6 if k==2 else 8
 for j,key in enumerate(native.fields):
  if key in expected and key!='p99_ms':assert float(expected[key])==r[j],(a,i,group,key,expected[key],r[j])
 if k==0 and seed==2101:
  z=next(x for x in read('fork') if x['arm']==a and int(x['seed'])==seed)
  assert r[24]==float(z['Z']) and r[25]==float(z['Z_caps'])
 active=tr[:,3]>0
 if delayed:active[1:]=active[1:]|active[:-1]
 dt=np.sort(tr[3000:13500,8][active[3000:13500]])
 assert (dt[int(.99*len(dt))] if len(dt) else 0)==r[15] and r[15]<.2
 assert not tr[13500:15000,15].any() and r[11]==0
 wind=data[1][0,:16500*(3*n+17)].reshape(16500,-1)[:,-3:].copy()
 shadow=np.random.default_rng(seed+90000).uniform(-1,1,(16500,n)).astype('f')
 mask=sc[0][2]
 for shadowed in (0,1):
  e=np.zeros(5)
  assert native.lib.play(n,mask,1,shadowed,*map(native.ptr,[tr,data[2],wind,shadow,e]))==0
  assert e[4]==(54000 if n==6 else 48000)*mask.bit_count() and not e[:4].any(),e
 return float(r[15])
def main(create=False):
 for p in ['lock.sha256','selection.sha256','recovery.sha256']+([] if create else ['checksums.sha256']):
  subprocess.run(['sha256sum','-c','--quiet',p],check=True)
 if not create:
  assert set(files())=={line.split('  ',1)[1] for line in Path('checksums.sha256').read_text().splitlines()}
 assert native.lib.invariants()==0
 old=js('smoke');new=native.smoke()
 assert all(r['trace']==q['trace'] for r,q in zip(old,new))
 dec=js('decision');arms=dec['arms'];assert arms[:4]==['A','Atau','B','C'] and len(arms) in (4,5)
 reps={};secs=0;final_sec=0;peak=0;delayed=js('timing')['T']=='Atau'
 for a in arms:
  keys=[]
  for i in range(3):
   key,s,t,h=reconstruct(a,i,a=='Atau' or (a not in ['A','Atau'] and delayed),save=create)
   keys.append(key);secs+=s;final_sec+=t;peak=max(peak,h)
  reps[a]=min(keys)[3]
  seal=js(a+'_seal')
  assert seal['representative']==reps[a] and seal['sha256']==[sha(f'raw/{a}_{i}.npz') for i in range(3)]
  print('verified',a,reps[a],flush=True)
 for name in ['curve','final','fork']:
  assert read(name)==sum([read(f'{name}_{a}'+s) for a in arms for s in ([''] if name=='fork' else ['_0','_1','_2'])],[])
 blocks={tag:cases(tag) for tag in ['main','confirm']}
 data=blocks['main'];champ=decisions(data,arms,reps)
 assert len(data)==(3*len(arms)+4)*3
 assert {a for a,i,k in blocks['confirm']}=={champ,'A','E1c','E3','Explore-Frozen'}
 assert all(i==reps.get(a,-1) for a,i,k in blocks['confirm'])
 teststats(blocks,arms,reps)
 lat=[replay(a,i,k,data[a,i,k][0]) for a,i in reps.items() for k in native.groups]
 lat.append(replay(champ,reps[champ],'front',blocks['confirm'][champ,reps[champ],'front'][0],2201))
 for tag,table in blocks.items():
  for (a,i,k),rows in table.items():
   if a not in arms:continue
   for r in rows:
    if hard(r,k):lat.append(replay(a,i,k,r,int(r['seed'])))
  for (_,_,k),rows in table.items():
   for r in rows:
    if not float(r['healthy_awake']) and not float(r['storm_awake']) and tag=='main':
     assert r['healthy_v']==data['Frozen-Base',-1,k][int(r['seed'])-2101]['healthy_v']
 report=dict(integrity='PASS',scope_complete=False,missing=['L1e-HandRef'],champion=champ,representatives=reps,
  timing=js('timing')['T'],iso=js('iso_trigger')['win'],training_lives=49152*len(arms),selection_lives=768*len(arms),
  training_steps=49152*66000*len(arms),selection_steps=768*66000*len(arms),training_seconds=secs,selection_seconds=final_sec,
  training_and_selection_p99_max_ms=peak,main_lives=24*len(data),confirm_lives=16*len(blocks['confirm']),forks=24*len(arms),
  replay_count=len(lat),invariant_samples=100000,max_residual=0.,shadow_max_error=0.,max_torque=0.,next_stage=False)
 for tag,t in blocks.items():
  report[tag+'_p99_max_ms']=max(float(r['p99_ms']) for v in t.values() for r in v)
  report[tag+'_hard_failures']={a:sum(hard(r,k) for (b,i,k),v in t.items() if b==a for r in v) for a in sorted({a for a,i,k in t})}
 report['extra_training_recompute_lives']=512
 report['latency']={}
 for a in arms:
  p=np.concatenate([np.load(f'raw/{a}_{i}_archive.npz')['max_p99_ms'] for i in range(3)])
  sel={int(r['rep']):int(r['id']) for r in read('final') if r['arm']==a and r['rank']=='1'}
  f=sum([read(f'conditions_{a}_{i}') for i in range(3)],[])
  report['latency'][a]=dict(pool_max=float(max(p)),generations_over=int((p>=.2).sum()),final_pool_max=max(float(r['p99_ms']) for r in f),
   final_pool_over=sum(float(r['p99_ms'])>=.2 for r in f),selected_max=max(float(r['p99_ms']) for r in f if sel[int(r['rep'])]==int(r['id'])),
   main_max=max(float(r['p99_ms']) for (b,i,k),rows in data.items() if b==a for r in rows))
 if create:native.dump('results/audit.json',report)
 else:assert report==js('audit')
 print('PASS, replay p99 max ms',max(lat),'missing anchor',report['missing'],flush=True)
def files():
 return sorted(str(p) for p in Path('.').rglob('*') if p.is_file() and p.parts[0] not in {'tmp','__pycache__','.cache','.config'} and p.name!='checksums.sha256')
if __name__=='__main__':main()
