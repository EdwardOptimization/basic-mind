#!/usr/bin/env python3
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
from pathlib import Path
import math,csv,json,hashlib,statistics as st,lzma,sys
import numpy as np
os.chdir(Path(__file__).resolve().parent)
R=Path('results');A=Path('../e4_0_causal_fork_and_rank_audit')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def checkfile(f):
 for line in Path(f).read_text().splitlines():
  h,p=line.split('  ',1)
  assert sha(p)==h,p
def rows(p):
 with open(p) as f:return list(csv.DictReader(f))
def avg_ranks(x):
 a=sorted(x);return [a.index(y)+(a.count(y)+1)/2 for y in x]
def rank(x):return sorted(range(32),key=lambda i:(-x[i],i))
def pair(x,y):
 c=d=nx=ny=0
 for i in range(32):
  for j in range(i):
   a=x[i]-x[j];b=y[i]-y[j]
   nx+=int(a!=0);ny+=int(b!=0);c+=int(a*b>0);d+=int(a*b<0)
 top=lambda k:len(set(rank(x)[:k])&set(rank(y)[:k]))
 return dict(rho=st.correlation(avg_ranks(x),avg_ranks(y)),r=st.correlation(x,y),tau=(c-d)/math.sqrt(nx*ny),hit8=top(8),hit3=top(3),recall8=top(8)/8,recall3=top(3)/3)
def close(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-12),(a,b)
def checkpair(a,b,r):
 m=pair(a,b)
 for k,w in m.items():close(r[k],w)
 for k,cut,h in [('passed',.60,5),('ideal',.75,6)]:assert str(r[k])==str(m['rho']>=cut and m['hit8']>=h)
def score(a,k):
 out=[]
 for life in a:
  v,cap,allcap=([float(x[j]) if x[10]==0 else 0. for x in life] for j in [6,7,13])
  mu=st.fmean(v)
  out.append(mu if k=='pure_mean' else .4*mu+.4*st.median(v)+.2*st.quantiles(v,method='inclusive')[0]+2*st.fmean(cap)+.25*st.fmean(allcap))
 return out
def safe(x,n):return all(x[j]==0 for j in (1,2,3,10,11,18,20)) and (n==6 or x[4]<=200)
def verify_open(checkpoints,s):
 with lzma.open(R/'open.csv.xz','rt') as f:
  raw=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(0,2,3,4,5,8,9,11))
 assert raw.shape==(96000,8)
 raw=raw.reshape(2,4,2,6000,8)
 for n in [6,8]:
  c=np.load(R/f'cpp{n}.npy')
  assert c.shape==(2,6000,7*n+41)
  data=np.load(R/f'inputs{n}.npz')['ctrl_force']
  assert np.array_equal(c[:,:,:n+3],np.repeat(data,4,axis=1))
  assert np.array_equal(c[:,1:,n+3:2*n+10],c[:,:-1,4*n+24:5*n+31])
  for variant in ['orig','tol','contact','jac']:
   g=np.load(R/f'{variant}{n}.npy')
   assert g.shape==(6,6000,3*n+18) and np.isfinite(g).all()
   assert not g[1,:,2*n+14:2*n+17:2].any() and not c[1,:,-n-3:-n:2].any()
   cfg=s['configs'][str(n)][variant]
   assert cfg==json.loads((R/f'config{n}.json').read_text())[variant]
   assert g[:,:,-1].max()<cfg['pool'] and g[:,:,-3].max()<cfg['njmax']
   for i in range(2):
    gpu=g[i,:,:-1].astype(float);ref=c[i,:,4*n+24:]
    o=raw[(n-6)//2,['orig','tol','contact','jac'].index(variant),i]
    assert (o[:,0]==n).all() and (o[:,1]==10*i).all() and np.array_equal(o[:,2],np.arange(1,6001))
    assert np.array_equal(o[:,5],ref[:,-3]) and np.array_equal(o[:,6],gpu[:,-3]) and not o[:,7].any()
    for idx,part in [(3,slice(0,n+7)),(4,slice(n+7,2*n+13))]:
     np.testing.assert_allclose(o[:,idx],abs(gpu[:,part]-ref[:,part]).max(1),rtol=6e-8,atol=0)
    for y in checkpoints:
     if (int(y['n']),y['variant'],int(y['mask']))!=(n,variant,10*i):continue
     k=int(y['step'])-1
     q=ref[k];w=gpu[k]
     for src,name in [(q,'cpu'),(w,'gpu')]:
      assert src[-n-4:-4].tolist()==json.loads(y['tau_'+name])
      close(src[-4],y['com_z_'+name]);close(src[-3],y['ncon_'+name])
      close(1000*math.hypot(*src[n+7:n+9]),y['speed_'+name])
     for key,part in [('qpos',slice(n+7)),('qvel',slice(n+7,2*n+13))]:
      close(abs(q[part]-w[part]).max(),y[key])
      close(abs(q[part]-g[i+4,k,part]).max(),y['local_'+key])
     u,v=q[3:7],w[3:7]
     deg=2*math.degrees(math.acos(min(1.,abs(u@v)/(math.hypot(*u)*math.hypot(*v)))))
     assert abs(deg-float(y['angle_deg']))<4e-6
    r=next(a for a in s['open_stats'] if (int(a['n']),a['variant'],int(a['mask']))==(n,variant,10*i))
    assert int(r['ncon_diff'])==sum(gpu[:,-3]!=ref[:,-3])
    assert int(r['local_contact_diff'])==sum(g[i+4,:,-4]!=ref[:,-3])
    close(r['local_v_p99'],np.quantile(abs(g[i+4,:,n+7:2*n+13]-ref[:,n+7:2*n+13]).max(1),.99))

def main():
 for f in ('lock.sha256','diagnostic.sha256','inputs.sha256','order.sha256'):checkfile(f)
 for p in Path('raw').iterdir():assert sha(p)==sha(A/p)
 panel=Path('raw/panel.bin').read_bytes()
 assert len(panel)==32*208
 for i,r in enumerate(rows(A/'results/candidates.csv')):
  assert i==int(r['id']) and hashlib.sha256(panel[208*i:208*i+208]).hexdigest()==r['sha256']
 assert i==31
 s=json.loads((R/'summary.json').read_text())
 ranks=rows(R/'rankings.csv');assert len(ranks)==32*44
 old=rows(A/'results/ranks.csv');allr={}
 names='Historical Baseline Fixed Multi Shoot Combo Det OrdFixed OrdMulti OrdShoot OrdCombo'.split()
 assert len(s['metrics'])==44 and len(s['safety'])==22
 for n in [6,8]:
  for source,label in [('CPU','CPU'),('Warp','Historical')]:
   tab=rows(A/f'results/{source}Long{n}.csv')
   for j,x in enumerate(tab):
    assert [int(x[k]) for k in ('id','seed','mask')]==[j//8,j%8+1,10 if n==8 else [10,2,40,32,10,8,40,32][j%8]]
   a=np.array([list(map(float,list(x.values())[3:])) for x in tab]).reshape(32,8,22)
   allr[n,label]=a
   gold=[x for x in old if x['mode']==source+'Long' and int(x['body'])==n]
   for k in ['S','pure_mean']:
    v=score(a,k)
    for j,x in enumerate(gold):
     assert j==int(x['id']) and rank(v).index(j)+1==int(x['rank_'+k])
     close(v[j],x[k])
    assert len(gold)==32
  for label in names[1:]:
   obj=np.load(R/f'{label}{n}.npz')
   a=obj['r'];allr[n,label]=a
   m=32 if label.removeprefix('Ord') in ['Multi','Combo'] else 8
   assert a.shape==(32,m,22) and np.isfinite(a).all() and not a[:,:,[11,18,20]].any()
   assert list(obj['fields'])==list(tab[0])[3:]
   assert obj['cfg'][:,0].tolist()==([10]*m if n==8 else [10,2,40,32,10,8,40,32]*(m//8))
   assert (obj['cfg'][:,1:]==1).all()
   meta=json.loads((R/f'{label}{n}.json').read_text())
   assert meta['B']==32*m and meta['T']==16500 and meta['S']==m
   assert [x[0] for x in meta['resets']]==(list(range(3000,13500,1500)) if label.removeprefix('Ord') in ['Shoot','Combo'] else [])
   assert len(meta['checks'])==7 and all(x['force_gear_damping_tau'] for x in meta['checks'])
   close(meta['tol'],1e-6 if label in ['Baseline','Det'] else 1e-8)
   close(meta['throughput'],32*m/meta['seconds'])
  for k in ['S','pure_mean']:
   c=allr[n,'CPU'];v=score(c,k)
   for name in names:
    u=score(allr[n,name],k)
    subset=[r for r in ranks if (r['name'],int(r['n']),r['metric'])==(name,n,k)]
    assert [int(x['id']) for x in subset]==list(range(32))
    for j,x in enumerate(subset):
     close(x['cpu'],v[j]);close(x['gpu'],u[j])
     assert int(x['cpu_rank'])==rank(v).index(j)+1 and int(x['gpu_rank'])==rank(u).index(j)+1
    checkpair(v,u,next(r for r in s['metrics'] if (r['name'],r['n'],r['metric'])==(name,n,k)))
   checkpair(score(c[:,:4],k),score(c[:,4:],k),next(r for r in s['split'] if r['n']==n and r['metric']==k))
 for r in s['by_seed']:
  n=r['n'];a=allr[n,r['name']][:,r['seed']-1]
  assert r['prefix_falls']==sum(x[21]>0 for x in a) and r['falls']==sum(x[10] for x in a)
  assert r['healthy_distinct']==len(set(a[:,0])) and r['healthy_awake']==sum(x[1]>0 for x in a)
  if r['seed']<=8:
   assert r['safe_but_cpu_fell']==sum(safe(x,n) and y[10] for x,y in zip(a,allr[n,'CPU'][:,r['seed']-1]))
 for r in s['paired']:
  a=allr[r['n'],r['left']][:,:8];b=allr[r['n'],r['right']]
  checkpair(score(a,r['metric']),score(b,r['metric']),r)
  assert (a!=b).any(2).sum()==r['changed_lives']
  assert (a[:,:,10]!=b[:,:,10]).sum()==r['changed_falls']
 for r in s['safety']:
  n=r['n'];a=allr[n,r['name']];p=list(zip(a[:,:8].reshape(-1,22),allr[n,'CPU'].reshape(-1,22)))
  yes=[(x,y) for x,y in p if safe(x,n)];bad=sum(not safe(y,n) for _,y in yes)
  assert r['safe']==len(yes) and r['false']==bad and r['false_fall']==sum(y[10] for _,y in yes)
  close(r['conditional'],bad/len(yes));close(r['unconditional'],bad/256)
  assert r['fall_miss']==sum(y[10] and not x[10] for x,y in p) and r['cpu_fall']==sum(y[10] for x,y in p)
  assert r['gpu_fall']==sum(x[10] for x,y in p) and r['all_falls']==a[:,:,10].sum()
  if r['throughput']:close(r['throughput'],json.loads((R/f"{r['name']}{n}.json").read_text())['throughput'])
 for key,file in [('by_seed','by_seed'),('metrics','metrics'),('paired','repeat'),('split','split'),('safety','safety')]:
  assert rows(R/(file+'.csv'))==[{k:str(v) if v is not None else '' for k,v in x.items()} for x in s[key]]
 for name in names:
  for col in ['passed','ideal']:assert s['gates'][name][col]==all(x[col] for x in s['metrics'] if x['name']==name)
 checkpoints=rows(R/'checkpoints.csv');assert len(checkpoints)==96
 for x in checkpoints:
  a,b=map(json.loads,[x['tau_cpu'],x['tau_gpu']]);assert len(a)==len(b)==int(x['n'])
  if int(x['mask']):assert a[1]==a[3]==b[1]==b[3]==0
  close(x['tau_good_abs'],max(abs(u-v) for u,v in zip(a,b)))
  close(x['com_z_abs'],abs(float(x['com_z_gpu'])-float(x['com_z_cpu'])))
 assert len(rows(R/'duplicates.csv'))==120
 assert s['duplicates']==rows(R/'duplicates.csv') and s['open_stats']==rows(R/'open_stats.csv')
 assert len(s['paired'])==20
 assert len(s['by_seed'])==384
 for file in ['closed','duplicate','ordered']:
  raw=Path('logs',file).read_text()
  for k in ['solver','linesearch']:assert s['warnings'][file][k]==raw.count(k+' iterations limit reached')
 assert (Path('figures/e4_0g_gpu_warp_diagnosis.png').read_bytes()[:8]==bytes.fromhex('89504e470d0a1a0a'))
 assert '占位' not in Path('REPORT.md').read_text()
 verify_open(checkpoints,s)
 return dict(status='PASS',candidate_hashes=32,truth_lives=512,ranking_pairs=44,half_pairs=4,repeat_pairs=20,rank_rows=len(ranks),checkpoints=96,open_rows=96000,gates=s['gates'])
if __name__=='__main__':
 if not __debug__:raise RuntimeError('enable assertions')
 if sys.argv[1:]==['--seal']:
  result=main();(R/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
  items=[p for root in ['.','raw','figures','results','logs'] for p in Path(root).glob('*') if p.is_file() and p.name!='checksums.sha256' and not p.is_symlink()]
  Path('checksums.sha256').write_text(''.join(f'{sha(p)}  {p}\n' for p in sorted(items)))
 checkfile('checksums.sha256')
 result=main()
 assert result==json.loads((R/'audit.json').read_text())
 print(json.dumps(result))
