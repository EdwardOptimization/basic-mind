from protocol import *
from physics import *
gpu=ct.CDLL('./cache/gpu.so')
def launch(w,op,arrays,n,steps,mode):
 assert gpu.launch(ct.c_void_p(wp.get_stream().cuda_stream),w,op,*[ct.c_void_p(x.ptr) if x is not None else None for x in arrays],n,steps,mode)==0
def fixture_gpu(dna,arms,a,y):
 w=len(arms);n=(y.shape[1]-3)//2
 state=wp.zeros((w,gpu.bytes()),dtype=wp.uint8)
 jobs=np.column_stack([np.zeros(w),arms]).astype('i')
 out=wp.zeros((w,500,n))
 args=[state,*map(wp.array,[dna,a,jobs])]+[None]*6+[out,wp.array(y)]
 for _ in range(500):launch(w,0,args,n,500,1)
 return out.numpy().copy()
class Batch(Physics):
 def __init__(self,name,w,worlds):
    super().__init__(name,w)
    self.name=name
    self.initial=[]
    for key in ('actuator_gear','dof_damping'):
        x=getattr(self.m,key)
        b=wp.array(np.repeat(x.numpy(),w,axis=0),dtype=x.dtype)
        setattr(self.m,key,b)
        self.initial.append((b,wp.clone(b)))
    self.state=wp.zeros((w,gpu.bytes()),dtype=wp.uint8)
    self.dna=wp.zeros((w,72))
    self.a=wp.zeros((worlds,4200,32))
    self.jobs=wp.zeros((w,2),dtype=int)
    self.out=wp.zeros((w,32))
    self.mode=0
    self.graphs={}
    self.capture()
    self.graphs[0]=self.graph
 def tick(self):
    d=self.d;m=self.m
    common=[self.state,self.dna,self.a,self.jobs,d.qpos,d.qvel,d.qfrc_actuator,m.actuator_gear,m.dof_damping,d.overflow]
    def go(op):launch(self.w,op,common+[self.out if op==2 else d.ctrl,None],self.n,4200,self.mode)
    go(0)
    for _ in range(4):
        mw.step(m,d)
        go(1)
    go(2)
 def evaluate(self,dna,arms,seeds,mode=0):
    self.mode=mode
    if mode not in self.graphs:
        self.state.zero_()
        self.capture()
        self.graphs[mode]=self.graph
    self.graph=self.graphs[mode]
    for x,src in self.initial:wp.copy(x,src)
    self.reset();self.out.zero_();self.state.zero_()
    self.dna.assign(dna)
    self.jobs.assign(np.column_stack([np.arange(self.w)%len(seeds),arms]).astype('i'))
    self.a.assign(np.stack([schedule(s,self.n) for s in seeds]))
    wp.synchronize()
    self.run(4200)
    x=self.out.numpy().astype('d')
    assert np.isfinite(x).all() and not x[:,28].any() and not self.d.overflow.numpy().any() and (x[:,29]==(0 if mode==3 else 12000)).all() and not x[:,30].any(),(x[:,28:].max(0),x[:,28:].min(0),self.d.overflow.numpy().max())
    return x
if __name__=='__main__':
 p=192
 dna=ask(opt(777,p))[0]
 w=2*p*4
 arms=np.arange(w)//(w//2)
 for body in train:
    b=Batch(body,w,4)
    for mode in [0,2,3]:
        t=time.monotonic()
        x=b.evaluate(np.tile(np.repeat(dna,4,0),(2,1)),arms,range(8101,8105),mode)
        print(body,mode,time.monotonic()-t,x.mean(0),flush=True)
        np.save(f'tmp/{body}{mode}.npy',x)
