import sys,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(TMPDIR=str(Path('tmp').resolve()),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(Path('tmp').resolve()))
from audit import *
import csv,math,itertools
from scipy.special import betainc
from scipy.stats import t as student
from stats import summarize
def read(name):
 with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def independent():
 # Re-derive all endpoints directly from original FP64 speeds and hit flags.
 table={};rows={}
 for a in arms:
  data=read('summary_'+a)
  assert len(data)==len(arms[a])*16
  for r in data:
   b,s=r['arm'],int(r['seed']);key=(a,b,s)
   assert key not in rows and s in FORMAL and b in arms[a]
   calc=summarize(a,b,s)
   assert {k:str(v) for k,v in calc.items()}==r
   rows[key]=calc
   q=dict(np.load(file(*key)))
   table[key]=[math.fsum(q['v'][12000:15000])/3,math.fsum(q['v'][13500:15000])/1.5,int(np.count_nonzero(q['hit'][3000:15000])),bool((q['up']<=0).any())]
   for k,v in zip(['late_v','pure_v','captures'],table[key]):assert abs(v-calc[k])<1e-9
 items=[('front',X,0),('front',X,1),('front',X,2),('front',R,0),('front',R,1),('front',H,1),('rear',X,0),('rear',X,1),('hex12',X,0),('hex12',X,1)]
 for zero in [False,True]:
  out=read('sensitivity' if zero else 'contrasts');assert len(out)==10
  ps=[[],[]]
  for i,(a,b,k) in enumerate(items):
   def get(arm,s):
    z=table[a,arm,s];return 0 if zero and z[3] else z[k]
   d=[get(E,s)-get(b,s) for s in range(601,617)]
   mu=math.fsum(d)/16;se=math.sqrt(math.fsum((x-mu)**2 for x in d)/240)
   p=betainc(7.5,.5,15/(15+(mu/se)**2)) if se else float(mu==0)
   # Doubled midranks by comparison counts, all subset sums with multiplicities.
   y=[x for x in d if x]
   ranks=[1+sum(abs(v)<abs(x) for v in y)+sum(abs(v)<=abs(x) for v in y) for x in y]
   obs=abs(sum(w if x>0 else -w for w,x in zip(ranks,y)))
   dist={0:1}
   for w in ranks:
    z={}
    for val,num in dist.items():
     for sign in (-1,1):z[val+sign*w]=z.get(val+sign*w,0)+num
    dist=z
   wp=sum(c for x,c in dist.items() if abs(x)>=obs)/2**len(y)
   ps[0].append(p);ps[1].append(wp)
   r=out[i];assert (r['id'],r['arena'],r['against'],r['metric'],r['n'])==(str(i+1),a,b,['late_v','pure_v','captures'][k],'16')
   for col,x in dict(t_p=p,w_p=wp,mean_diff=mu,ci_low=mu-student.ppf(.975,15)*se,ci_high=mu+student.ppf(.975,15)*se,m=len(y),positive=sum(x>0 for x in d)).items():
    assert abs(x-float(r[col]))<1e-9,(r,col,x)
  for i,r in enumerate(out):
   ok=float(r['mean_diff'])>0
   for v,col in zip(ps,['t_holm','w_holm']):
    adj=min(1,max(x*sum(y>=x for y in v) for x in v if x<=v[i]))
    assert abs(float(r[col])-adj)<1e-10
    ok=ok and adj<.05
   assert int(r['passed'])==ok
 return rows
def main():
 assert __debug__ and Path(sys.prefix).name=='gpu_physics'
 checkseal();init();physical_check()
 subprocess.run([sys.executable,'-B','hand.py','verify'],check=True)
 assert len(jobs())==len(list(Path('raw/lives').glob('*.npz')))==176
 assert json.load(open('raw/masks.json'))=={'front':[1,3],'rear':[5,7],'hex12':[1,3,5,7]}
 residual=odd();counter=[cf(n) for n in [8,12]]
 rows=independent()
 latency=np.concatenate([np.load(file(*k))['ms'][np.load(file(*k))['update'].astype(bool)] for k in rows if k[1]==E])
 per=max(r['p99_ms'] or 0 for r in rows.values() if r['arm']==E)
 print('stats checked, starting 176 independent replays and shadows',flush=True)
 with ThreadPoolExecutor(16) as pool:details=list(pool.map(replay,jobs()))
 audit=dict(dna=digest(dna),payload_bytes=frozen().nbytes,quad_bitwise_frames=16500,quad_floats_per_frame=441,torque_counterfactual=counter,odd_cases=100000,odd_and_zero_residual=residual,mujoco=mj.__version__,fp64=True,initial_contacts=0,lives=len(details),steps_per_path=sum(x['substeps'] for x in details),bad_joint_checks_per_path=sum(x['torque_checks_per_path'] for x in details),max_pen_mm=max(x['max_pen_mm'] for x in details),max_speed_abs_error_m_s=max(x['velocity_error'] for x in details),torque=0.,shadow_state_changes=0,independent_global_holm=True,p99_ms=float(np.percentile(latency,99)),worst_life_p99_ms=per,latency_pass=bool(per<.2),replays=details)
 path=Path('results/audit.json')
 if sys.argv[1:]==['record']:
  with path.open('x') as f:json.dump(audit,f,indent=2)
 else:
  assert json.loads(path.read_text())==audit
  subprocess.run(['sha256sum','--quiet','-c','checksums.sha256'],check=True)
 assert per<.2,per
 print('PASS',len(details),'lives',audit['p99_ms'],per,flush=True)
if __name__=='__main__':main()
