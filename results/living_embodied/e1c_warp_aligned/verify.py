"""Run with gpu_physics/bin/python -B verify.py. Exit 2 means verified scientific failure."""
import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
if os.environ.get("E1C_CHECK")!="1":
 os.environ["E1C_CHECK"]="1"
 os.execv("/bin/bash",["bash","-c",'source env.sh; exec "$P" -B verify.py'])
assert __debug__ and sys.flags.dont_write_bytecode
import csv,hashlib,json,re,subprocess,importlib.metadata as im
import numpy as np
from isolate import guard

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def evidence():
 assert im.version('mujoco')==im.version('mujoco-warp')=='4.2.0' and im.version('warp-lang')=='1.20.1'
 assert sha('../l1b_living_quadruped/raw/warm.pt')=='d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d'
 assert sha('core.hpp')==sha('../e1b_fixed_evodna/core.hpp')
 for name in ['raw/pretrain.sha256','raw/predev.sha256','checksums.sha256']:
  files=set()
  for line in Path(name).read_text().splitlines():
   digest,file=line.split(None,1)
   assert file not in files and Path(file).resolve().is_relative_to(Path.cwd())
   files.add(file)
   assert sha(file)==digest,file
  if name=='checksums.sha256':
   actual={str(p) for f in [Path('raw'),Path('results'),Path('figures')] for p in f.rglob('*') if p.is_file()}
   actual|={str(p) for p in Path('.').iterdir() if p.is_file() and p.name!='checksums.sha256'}
   assert files==actual,files^actual
 assert not re.search(r'(?i)torque|qfrc|actuator|mjData|mjModel|gear|mask|seed|\bcap\b|w_best|if\s*\([^)]*\b(speed|td|v|mean)\b|\bc\s*-\s*w\b',Path('core.hpp').read_text())
 for file in 'core.hpp controller.cu native.cpp gpu.py sim.py train.py policy.py select_cpu.py validate.py development.py'.split():
  code=Path(file).read_text()
  assert not re.search(r'healthy_basis|synergy_stream|import common|from common|\bGate\b|\b(svd|eigh|backward|autograd|w_best)\b|\b60[1-9]\b|\b61[0-6]\b|candidate\.npz|e1b_fixed_evodna',code),file
 assert 'mjCONE_ELLIPTIC' in Path('native.cpp').read_text()
 assert 'nconmax=12,njmax=48' in Path('gpu.py').read_text()
 assert set(json.loads(Path('raw/hand_hashes.json').read_text()))=={'common.py','synergy_stream.py','raw/healthy_basis.npz'}
 assert not any('formal' in str(p).lower() or 'hex12' in str(p).lower() for p in Path('raw').rglob('*'))
def step0():
 import alignment,sim
 a,e=alignment.run()
 assert a==json.loads(Path('results/alignment_audit.json').read_text())
 np.testing.assert_array_equal(e,np.load('raw/errors.npy'))
 bench=list(csv.DictReader(open('results/speed_bench.csv')))
 assert [int(r['B']) for r in bench]==[1024,2048,4096,8192]
 for r in bench:
  assert min(float(r[k]) for k in ('physics_steps_s','lives_s','active','healthy_v'))>0
  assert abs(float(r['closed_steps_s'])/37000-float(r['lives_s']))<1e-8
  assert abs(int(r['B'])/float(r['seconds'])-float(r['lives_s']))<1e-8
 z=np.load('raw/paired.npz');seeds=[*range(17,25),*range(101,109)]
 np.testing.assert_array_equal(z['seeds'],seeds)
 d,_=alignment.reference_gene()
 np.testing.assert_array_equal(sim.run(d,seeds)[0],z['cpu'])
 with open('results/sim2sim_e1b_dna.csv') as f:
  rows=list(csv.reader(f))[1:]
  for row,s,c,g in zip(rows,seeds,z['cpu'],z['gpu'],strict=True):
   np.testing.assert_array_equal(np.array(row,float),[s,*c,c[6]*(1-c[10]),*g,g[6]*(1-g[10])])
 assert np.isfinite(z['gpu']).all() and not z['gpu'][:,[11,18,20]].any()
def reproduce():
 from sim import run
 seeds=range(101,109)
 for mode,arm in enumerate(('EvoDNA-WarpAligned','Explore-Frozen','Frozen-Base','RandomDNA')):
  a=np.load(f'raw/{arm}.npz')
  if mode<3:m,t=run(a['dna'],seeds,mode=mode,trace=True)
  else:
   data=[run(g,[s],trace=True) for g,s in zip(a['dna'],seeds)]
   m,t=(np.concatenate(x,axis=1) for x in zip(*data))
  np.testing.assert_array_equal(np.delete(m[0],15,axis=1),np.delete(a['metrics'],15,axis=1))
  np.testing.assert_array_equal(np.delete(t[0],8,axis=2),np.delete(a['trace'],8,axis=2))
def main():
 evidence()
 step0()
 guard()
 for name in ['common.py','synergy_stream.py','raw/healthy_basis.npz']:
  try:sys.audit('open',str(Path('../l1e_lowdim_synergy_stream')/name),'r',0)
  except PermissionError:continue
  raise AssertionError(name)
 from audit_data import compute,rows,fields
 from lineage import check_lineage,equal
 from physical_check import check
 tables,result=compute()
 assert result==json.loads(Path('results/audit.json').read_text())
 assert result['symmetry']['double_check']<1e-6
 assert result['lineage']==check_lineage(deep=True)
 with open('results/dev_summary.csv') as f:
  reader=csv.reader(f)
  assert next(reader)==['arm','seed',*fields,'scored_pure','scored_pure_caps','scored_late','scored_early','scored_caps','scored_damage','climb']
  for got,expected in zip(reader,rows(tables),strict=True):
   assert got[0]==expected[0]
   equal(np.asarray(got[1:],float),expected[1:])
 reproduce()
 print('Independent native playback',check(),flush=True)
 subprocess.run([sys.executable,'-B','counterfactual.py'],check=True,env={**os.environ,'READONLY_RECHECK':'1'})
 print('PASS files, alignment, C++ replay, CRN, prefix, PGPE, selection, traces, gates')
 for group in ('gate1','gate2'):print(group,'failed',[k for k,v in result[group].items() if not v['passed']])
 print('STOP at development gate')
 return 0 if result['passed'] else 2
if __name__=='__main__':sys.exit(main())
