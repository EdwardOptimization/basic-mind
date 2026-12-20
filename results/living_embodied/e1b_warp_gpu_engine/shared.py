import os,sys,ctypes as ct, time, csv,json,hashlib,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
assert Path.cwd()==root
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-4:])
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TMPDIR=str(root),XDG_CACHE_HOME=str(root/'.cache'),MPLCONFIGDIR=str(root/'.mpl'),CUDA_CACHE_PATH=str(root/'.cuda'),WARP_CACHE_PATH=str(root/'.warp'))
import numpy as np,mujoco as mj
from weights import load
import importlib.util
path=root.parent/'l1e_lowdim_synergy_stream/quad_env.py'
spec=importlib.util.spec_from_file_location('quad_env',path)
quad=importlib.util.module_from_spec(spec);spec.loader.exec_module(quad)
assert mj.__version__=='4.2.0'
def params():
 w=load()
 return np.concatenate([x.ravel() for k in ('actor','pred') for x in w[k].values()]+[w['scale']])
def prior(seed):
 return np.random.default_rng(407000+seed).normal(0,.58,52).astype('f')
def model(s,perturb):
 m=mj.MjModel.from_xml_string(quad.xml());d=mj.MjData(m)
 if perturb:
  a,b=np.random.default_rng(s+7910).uniform(-1,1,2)
  m.body_mass[:]*=1+.15*a;m.body_inertia[:]*=1+.15*a
  m.geom_friction[:,0]*=1+.2*b
  mj.mj_setConst(m,d)
 mj.mj_resetData(m,d);mj.mj_forward(m,d)
 assert m.opt.cone==mj.mjtCone.mjCONE_ELLIPTIC and d.qpos.dtype==np.float64
 return m,d
def events(s,T):
 r=np.random.default_rng(s+20000)
 a=np.empty((T,169),'f')
 a[:,:38]=.0005*r.normal(size=(T,38));a[:,38:41]=.2*r.normal(size=(T,3))
 a[1500:3000,:41]*=10
 a[:,41:]=np.random.default_rng(s+50000).standard_normal((T,128),dtype='f')
 g=np.random.default_rng(s).uniform(size=(512,2))
 t=g[:,0]*(2*np.pi)-np.pi
 return a,((.6+g[:,1:]*.4)*np.column_stack([np.cos(t),np.sin(t)])).astype('f')
front=10
def inj(s):
 return [10,2,130,10,8,40,10,32,130,10,128,40,10,2,130,10][s-1]
names='healthy_v storm_v early_v late_v pure_v hurt_v health_on storm_on return_ms damage_on fall survived return_v updates health_updates goals ticks torque'.split()
def decode(o,T):
 x=np.asarray(o,dtype=float).reshape(-1,18)
 assert np.isfinite(x).all() and (x[:,15]<512).all() and (x[:,16]==T).all() and (x[:,17]==0).all(),x[:2]
 short=T==9250
 x[:,[0,1,2,3,4,5,12]]*=1000/np.array([1500,1500,1500,2500 if short else 3000,1250 if short else 1500,5500 if short else 12000,750 if short else 1500])
 return x
def write(file,rows,append=False):
 with open(file,'a' if append else 'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  if not f.tell():w.writeheader()
  w.writerows(rows)
def read(file):
 with open(file) as f:return list(csv.DictReader(f))
def gpuinfo():
 def info(q):return subprocess.check_output(['nvidia-smi','--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
 return dict(gpu=info('gpu=name,utilization.gpu,memory.used,memory.free'),other_pids=' '.join(i for i in info('compute-apps=pid').split() if i!=str(os.getpid())))
