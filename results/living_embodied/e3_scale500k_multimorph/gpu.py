import ctypes as ct, numpy as np, warp as wp
import importlib
from pathlib import Path
N=int(Path(__file__).stem[-1])
sim=importlib.import_module(f"sim{N}")
D=3*N+14
W=N+1+54*N
wp.config.quiet=True
wp.config.use_precompiled_headers=False
wp.init()
wp.set_device('cuda:0')
lib=ct.CDLL(f"./kernels{N}.so")
stream=ct.c_void_p(wp.get_stream().cuda_stream)
class Args(ct.Structure):
 _fields_=[(k,ct.c_void_p) for k in "state cfg dna wx goals net q vel quat ctrl gear damp force tau out stim record".split()]+[('B',ct.c_int),('T',ct.c_int)]
def params():
 n=np.fromfile("raw/net.bin" if N==8 else "raw/crawler.bin","f");i=0;ls=[]
 for a,b in [(D,128),(128,128),(128,N),(D+N,64),(64,64),(64,D)]:
  ls.extend([n[i:i+a*b].reshape(b,a).T.ravel(),n[i+a*b:i+a*b+b]])
  i+=a*b+b
 assert n.size-i==2*D
 return np.concatenate(ls+[n[i:]])
def events(seeds,T):
 w,g,n=sim.weather(seeds,T)
 return np.concatenate((w.astype('f'),n.reshape(len(seeds),T,N*18)),axis=2),g.astype('f')
def align(d,st,w):
 bufs=[wp.zeros((1,lib.state_bytes()),dtype=wp.uint8),wp.zeros(2,dtype=wp.int32),wp.array(d),wp.array(w),None,wp.array(params())]+[None]*8+[wp.zeros(22),wp.array(st),wp.empty((16500,W))]
 a=Args(*[x.ptr if x is not None else None for x in bufs],1,16500);p=ct.byref(a)
 for t in range(16500):
  assert lib.before(stream,p)==0 and lib.after(stream,p)==0
 wp.synchronize()
 return bufs[-1].numpy()

class Engine:
 def __init__(self,B,seeds,T=9250):
  import mujoco as mj, mujoco_warp as mw
  self.B=B;self.T=T;self.seeds=list(seeds)
  assert mj.mj_version()==4002000
  m=mj.MjModel.from_xml_path('raw/quad.xml' if N==8 else 'raw/crawler.xml');d=mj.MjData(m)
  mj.mj_resetData(m,d);mj.mj_forward(m,d)
  self.base=m
  self.m=a=mw.put_model(m)
  assert int(a.opt.cone)==1
  self.d=b=mw.put_data(m,d,nworld=B,nconmax=12,njmax=48)
  self.keys=('body_mass','body_inertia','body_invweight0','dof_invweight0','body_subtreemass','actuator_acc0','geom_friction','actuator_gear','dof_damping')
  for k in self.keys:
   v=getattr(a,k)
   setattr(a,k,wp.array(np.repeat(getattr(m,k)[None],B,axis=0).astype('f'),dtype=v.dtype))
  w,g=events(seeds,T)
  self.bufs=[wp.zeros((B,lib.state_bytes()),dtype=wp.uint8),wp.zeros((B,2),dtype=wp.int32),wp.zeros((B,52)),wp.array(w),wp.array(g),wp.array(params()),b.qpos,b.qvel,b.xquat,b.ctrl,a.actuator_gear,a.dof_damping,b.xfrc_applied,b.qfrc_actuator,wp.zeros((B,22))]
  assert all(v.is_contiguous for v in self.bufs)
  self.args=Args(*[v.ptr for v in self.bufs],None,None,B,T)
  def tick(phys=False):
   if not phys:assert lib.before(stream,ct.byref(self.args))==0
   for _ in range(4):mw.step(a,b)
   if not phys:assert lib.after(stream,ct.byref(self.args))==0
  self.reset(sim.decode(np.zeros((1,52))),[seeds[0]],np.array([[10,1,1]]))
  tick();wp.synchronize()
  with wp.ScopedCapture(force_module_load=False) as cap:tick()
  self.graph=cap.graph
  with wp.ScopedCapture(force_module_load=False) as cap:tick(True)
  self.physics=cap.graph
 def reset(self,dna,seeds,cfg):
  import copy,mujoco as mj,mujoco_warp as mw
  B=self.B;S=len(seeds)
  assert B%(len(dna)*S)==0 and set(cfg[:,0])<={2,8,10,32,40,128,130}
  assert len(cfg)==S
  if N==6:assert set(cfg[:,0])<={2,8,10,32,40}
  variants=[]
  for mask,mass,fr in cfg:
   m=copy.copy(self.base);d=mj.MjData(m)
   m.body_mass[1:]*=mass;m.body_inertia[1:]*=mass;m.geom_friction[:,0]*=fr
   mj.mj_setConst(m,d);variants.append(m)
  for k in self.keys:
   arr=np.stack([getattr(m,k) for m in variants]).astype('f')
   getattr(self.m,k).assign(arr[np.arange(B)%S])
  self.bufs[0].zero_()
  self.bufs[1].assign(np.tile(np.column_stack(([self.seeds.index(s) for s in seeds],cfg[:,0])).astype('i'),(B//S,1)))
  self.bufs[2].assign(np.repeat(np.atleast_2d(dna).astype("f"),B//len(dna),axis=0))
  self.bufs[-1].zero_()
  mw.reset_data(self.m,self.d)
  q=np.zeros((B,N+2,4),'f');q[:,:,0]=1;self.d.xquat.assign(q)
  wp.synchronize()
 def replay(self,n,physics=False):
  graph=self.physics if physics else self.graph
  for _ in range(n):wp.capture_launch(graph)
  wp.synchronize()
 def collect(self):
  o=self.bufs[-1].numpy().astype('d')
  assert np.isfinite(o).all() and not o[:,[11,18,20]].any() and (o[:,19]==self.T).all(),o[:2]
  A,E=(8000,9000) if self.T==9250 else (13500,15000)
  o[:,[0,6,8,9,17]]*=1000/np.array([1500,E-A,3000,1500,E-3000])
  o[:,19]=abs(self.d.time.numpy()-.02*self.T)
  assert o[:,19].max()<.5
  return o
 def run(self,dna,seeds,cfg):
  self.reset(dna,seeds,cfg);self.replay(self.T)
  return self.collect().reshape(len(dna),-1,22)
