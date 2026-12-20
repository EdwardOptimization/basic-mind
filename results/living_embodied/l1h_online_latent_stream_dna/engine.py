from guard import *
import ctypes as c, importlib.util, time
import numpy as np, torch, mujoco as mj
spec=importlib.util.spec_from_file_location('quad_env',ENV)
env=importlib.util.module_from_spec(spec)
spec.loader.exec_module(env)
torch.set_grad_enabled(False)
ck=torch.load(WARM,map_location='cpu',weights_only=True)
data=np.concatenate([v.numpy().flatten() for k in ('actor','pred') for v in ck[k].values()]+[ck[k].numpy() for k in ('scale','err')])
def net(x,key='actor'):
 a,b,d,e,f,g=[v.numpy() for v in ck[key].values()]
 h=np.tanh(d@np.tanh(a@x+b)+e)
 return h,f@h+g
def pointer(x):return c.c_void_p(x.ctypes.data)
lib=c.CDLL('./brain.so')
blas=c.CDLL(str(next((P(np.__file__).parent.parent/'numpy.libs').glob('*openblas*'))))
_,ctx=np.tanh._resolve_dtypes_and_context((np.dtype('f'),)*2)
np.tanh._get_strided_loop(ctx)
get=c.pythonapi.PyCapsule_GetPointer
get.restype=c.c_void_p
get.argtypes=[c.py_object,c.c_char_p]
lib.init(pointer(data),blas.scipy_cblas_sgemv64_,get(ctx,b'numpy_1.24_ufunc_call_info') and c.c_void_p(get(ctx,b'numpy_1.24_ufunc_call_info')))
model=mj.MjModel.from_xml_string(env.xml())
def weather(s,n):
 r=np.random.default_rng(20000+s)
 k=np.ones((n,1));k[1500:3000]=10
 return (r.normal(size=(n,38))*.0005*k).astype('f'),r.normal(size=(n,3))*.2*k
cols='torque health_v upright updates mismatch health_surprise storm_wake storm_surprise awake injury_v injury_cap early late_v late_cap pure_v pure_cap probe_errors switch_ms fall explained nQ silent_mismatch norm2 nQ_end'.split()
def simulate(jobs,mode=0,inj=120,probe=20,recovery=5,log=False,workers=16,phase='train'):
 seeds=sorted(set(j[0] for j in jobs))
 if phase=='train':assert set(seeds)<=set(range(1,13))
 elif phase=='valid':assert set(seeds)<=set(range(13,17))
 elif phase=='dev':assert set(seeds)<=set(range(101,105)) and P('raw/selection.json').exists()
 else:raise ValueError(phase)
 end=3000+inj*50
 n=end+recovery*50
 noise,force=map(np.stack,zip(*(weather(s,n) for s in seeds)))
 def goals(s):
  a=np.random.default_rng(s).uniform(size=(n,2))
  t=(a[:,0]*2-1)*np.pi
  return (.6+.4*a[:,1:])*np.stack((np.cos(t),np.sin(t)),1)
 g=np.stack([goals(s) for s in seeds])
 cfg=np.array([(seeds.index(s),arm,stream,sum(1<<i for i in bad)) for s,arm,stream,bad,p in jobs],np.int32)
 assert all(tuple(j[3]) in [(1,3),(1,),(3,),(5,),(7,),(1,7),(3,5)] for j in jobs)
 genes=np.array([j[-1] for j in jobs],np.float32,order='C')
 assert genes.shape==(len(jobs),26)
 out=np.zeros((len(jobs),len(cols)))
 logs=np.empty((len(jobs),n,65)) if log else None
 lib.batch(c.c_void_p(model._address),len(jobs),workers,end,n,probe*50,mode,*map(pointer,[cfg,genes,noise,force,g,out]),pointer(logs) if log else None)
 out[:,1:3]/=[1.5,1500]
 out[:,[8,9,11,12,14]]/=[50*inj,.05*inj,1.5,.1*probe,.05*probe]
 assert np.isfinite(out).all()
 return [dict(zip(cols,v.tolist())) for v in out],logs
