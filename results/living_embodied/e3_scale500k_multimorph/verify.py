import sys,os
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
os.environ.update(TMPDIR=str(root/'tmp'),XDG_CACHE_HOME=str(root/'.cache'),WARP_CACHE_PATH=str(root/'.cache/warp'),CUDA_CACHE_PATH=str(root/'.cache/cuda'),MPLCONFIGDIR=str(root/'.cache/mpl'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='24')
from examine import *
from check import align
from evolve import q,c
def verify_tables(data,seeds,path):
 rows=list(csv.reader(open(path)))[1:]
 assert len(rows)==len(seeds)*len(data)
 for i,(arm,r) in enumerate(data.items()):
  for j,s in enumerate(seeds):
   row=rows[i*len(seeds)+j]
   assert row[:2]==[arm,str(s)]
   a=r['metrics'][j];eq(np.array(row[2:],float),np.r_[a,physical(a)])
def verify_exact(d):
 r=dict(np.load('raw/tournament.npz'))
 idx=int(r['chosen'])
 qa,ca=final_cfg()
 for module,cfg,key in [(q,None,'front'),(q,qa,'mix'),(c,ca,'crawler')]:
  eq(module.run(d,TRAIN,cfg=cfg)[0],r[key][idx])
 v=dict(np.load('raw/validation.npz'))
 for module,cfg,key in [(q,None,'metrics'),(c,ca[:8],'crawler')]:
  w=module.weather(VALID,16500)
  for i in range(0,len(v['dna']),12):
   eq(module.run(v['dna'][i:i+12],VALID,data=w,cfg=cfg),v[key][i:i+12])
 for module,k in [(q,'qm'),(c,'cm')]:
  eq(module.margins(r['dna'],module.prefixes()),r[k])
def verification():
 import mujoco
 assert mujoco.mj_version()==4002000
 assert Path(sys.prefix)==root.parents[2]/'.venvs/gpu_physics'
 a=dev_audit()
 assert json.loads(json.dumps(a,default=lambda z:z.item()))==read('results/audit.json')
 d=np.load('raw/evo_dna_500k.npz')['dna']
 assert a['alignment']==[align(n,d,1) for n in (8,6)]
 verify_exact(d)
 from details import details
 assert read("results/diagnostics.json")==details()
 os.environ["E3_VERIFY"]="1"
 poison()
 with open("results/validation.csv") as f:
  rows=list(csv.DictReader(f))
 assert len(rows)==len(a["curve"])
 for row,expected in zip(rows,a["curve"]):
  assert all(str(value)==row[k] for k,value in expected.items())
 data={}
 subprocess.run([sys.executable,"-B","handref.py"],env={**os.environ,"E3_VERIFY":"1"},check=True)
 hand=load_hand(seeds)
 for s in seeds:Path(f"tmp/hand_{s}.npy").unlink()
 for i,name in enumerate(arms):
  r=data[name]=dict(np.load(f'raw/dev{i}.npz'))
  m,t=get_trace(sim,d,seeds,name,10,hand)
  eq(r['ids'],[trace_id(z) for z in t])
  eq(np.delete(r['metrics'],[15,19],1),np.delete(np.stack(list(map(ref,t))),[15,19],1))
  eq(r['replay'],replay(t,seeds,10,8))
  eq(r['shadow'],replay(t,seeds,10,8,True))
 verify_tables(data,seeds,'results/dev_summary.csv')
 lock=Path('LOCK.md').read_text()
 assert a['dna_sha256'] in lock
 if not a['passed']:
  assert 'DEV_STOP' in lock and not Path('raw/preformal.sha256').exists()
  assert not any(Path('results').glob('summary_*.csv')) and not Path('results/contrasts.csv').exists()
  print('Integrity OK. DEV_STOP', [k for g in ['gate1','gate2'] for k,v in a[g].items() if not v['passed']])
  return 2
 raise AssertionError('Unexpected gate outcome for this frozen DEV_STOP package')
if __name__=='__main__':sys.exit(verification())
