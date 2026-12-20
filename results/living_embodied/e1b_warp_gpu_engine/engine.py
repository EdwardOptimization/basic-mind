from shared import *
import warp as wp,mujoco_warp as mw
wp.config.quiet=True
wp.init()
wp.set_device('cuda:0')
lib=ct.CDLL('./gpu.so')
stream=ct.c_void_p(wp.get_stream().cuda_stream)
assert lib.setup(stream)==0
class Args(ct.Structure):
 _fields_=[(k,ct.c_void_p) for k in 's cfg dna env goal weights q v rot ctrl gear damp force x h b y out torque'.split()]+[('B',ct.c_int),('T',ct.c_int)]
class Engine:
 def __init__(self,B,seeds,T=9250,train=False):
  self.B,self.T=B,T
  self.seeds=list(seeds)
  assert B>=len(seeds)
  self.variants=[model(s,train and s<=16) for s in seeds]
  m,d=self.variants[0]
  self.m=a=mw.put_model(m);self.d=b=mw.put_data(m,d,nworld=B,nconmax=12,njmax=48)
  self.fields={}
  for k in ('body_mass','body_inertia','body_invweight0','dof_invweight0','body_subtreemass','actuator_acc0','geom_friction','actuator_gear','dof_damping'):
   v=getattr(a,k)
   arr=np.stack([getattr(mi,k) for mi,_ in self.variants]).astype('f')
   self.fields[k]=arr
   setattr(a,k,wp.array(arr[np.arange(B)%len(seeds)],dtype=v.dtype))
  ev,go=zip(*(events(s,T) for s in seeds))
  self.buffers=[wp.zeros((B,lib.state_bytes()),dtype=wp.uint8),wp.zeros((B,4),dtype=wp.int32),wp.zeros((B,52)),wp.array(np.stack(ev)),wp.array(np.stack(go)),wp.array(params()),b.qpos,b.qvel,b.xquat,b.ctrl,a.actuator_gear,a.dof_damping,b.xfrc_applied]+[wp.empty((B,k)) for k in [46,128,128,38,18]]+[b.qfrc_actuator]
  assert all(x.is_contiguous for x in self.buffers)
  self.args=Args(*[x.ptr for x in self.buffers],B,T)
  self.arg=ct.byref(self.args)
  self.train=train
  self.reset([prior(0)],[0])
  self.tick();wp.synchronize()
  with wp.ScopedCapture(force_module_load=False) as cap:self.tick()
  self.graph=cap.graph
  with wp.ScopedCapture(force_module_load=False) as cap:
   for _ in range(4):mw.step(a,b)
  self.phys=cap.graph
  self.peak=wp.get_mempool_used_mem_high('cuda:0')/2**20
  assert self.peak<6600,self.peak
 def tick(self):
  assert lib.before(stream,self.arg)==0
  for j in range(4):mw.step(self.m,self.d)
  assert lib.after(stream,self.arg)==0
 def reset(self,genes,idx,tracking=None):
  B=self.B-(8 if tracking is not None else 0); assert B%(len(idx)*len(genes))==0
  ix=np.resize(idx,B)
  if tracking is not None:ix=np.r_[ix,16:24]
  if self.train:
   for k,arr in self.fields.items():
    if k not in ('actuator_gear','dof_damping'):getattr(self.m,k).assign(arr[ix])
  cfg=np.zeros((self.B,4),"i");cfg[:,0]=ix
  cfg[:,1]=[inj(self.seeds[i]) if self.train and self.seeds[i]<=16 else front for i in ix]
  cfg[:,2]=8500 if self.T==9250 else 15000
  self.buffers[1].assign(cfg)
  dna=np.repeat(np.array(genes,dtype="f"),B//len(genes),axis=0)
  if tracking is not None:dna=np.vstack((dna,np.tile(tracking,(8,1))))
  self.buffers[2].assign(dna)
  self.buffers[0].zero_()
  mw.reset_data(self.m,self.d)
  self.d.xquat.assign(np.broadcast_to(np.array([1.,0.,0.,0.],'f'),(self.B,10,4)).copy())
 def replay(self,n,phys=False):
  g=self.phys if phys else self.graph
  for _ in range(n):wp.capture_launch(g)
  wp.synchronize()
 def collect(self):return decode(self.buffers[-2].numpy(),self.T)
 def run(self,genes,idx):
  self.reset(genes,idx)
  self.replay(self.T)
  return self.collect()
if __name__=='__main__':
 print(gpuinfo())
 a=Engine(128,range(1,17),train=True)
 print(a.peak,lib.state_bytes())
 a.reset([prior(0)],list(range(8)));a.replay(1)
 print(a.d.qpos.numpy()[0],a.buffers[13].numpy()[0])
 a.replay(9249);print(a.collect()[:8])
