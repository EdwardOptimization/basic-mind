from host import *
from physics import *
gpu=ct.CDLL('./cache/gpu.so')
def launch(w,z,dna,start,data,jobs,physics,out,k,L,fixture,mode):
 d=physics
 arrays=[z,dna,start,data,jobs]+([d.qpos,d.qvel,d.qacc_warmstart,d.ctrl,d.overflow] if d else [None]*5)+[out]
 assert gpu.launch(ptr(wp.get_stream().cuda_stream),w,*[ptr(x.ptr) if x is not None else ptr() for x in arrays],k,L,ptr(fixture.ptr) if fixture is not None else ptr(),mode)==0
def parity(genomes,arms,f,a,y,k):
 w=len(genomes)
 z=wp.zeros((w,gpu.bytes()),dtype=wp.uint8)
 jobs=wp.array(np.array([[0,i] for i in arms],'i'),dtype=int)
 dna,start,data,signal=map(wp.array,(genomes,f,a,y))
 out=wp.zeros((w,500,k))
 for i in range(500):launch(w,z,dna,start,data,jobs,None,out,k,500,signal,1)
 return out.numpy().copy()
class Batch(Physics):
 def __init__(self,body,w,worlds):
    super().__init__(body,w)
    self.z=wp.zeros((w,gpu.bytes()),dtype=wp.uint8)
    self.dna=wp.zeros((w,154))
    self.start=wp.zeros((worlds,128,16))
    self.L=len(schedule(1))
    self.data=wp.zeros((worlds,self.L,32))
    self.jobs=wp.zeros((w,2),dtype=int)
    self.out=wp.zeros((w,24))
    self.zero=False
    self.load(np.zeros((w,154),'f'),np.zeros(w,'i'),range(1,1+worlds))
    self.capture()
 def load(self,dna,arms,seeds):
    self.reset();self.z.zero_();self.out.zero_()
    self.dna.assign(dna);self.jobs.assign(np.column_stack((np.arange(self.w)%len(seeds),arms)).astype('i'))
    self.data.assign(np.stack([schedule(s) for s in seeds]))
    self.start.assign(np.stack([birth(s) for s in seeds]))
    wp.synchronize()
 def tick(self):
    args=(self.w,self.z,self.dna,self.start,self.data,self.jobs,self.d,self.out,self.n,self.L,None)
    launch(*args,2 if self.zero else 0)
    super().tick()
    launch(*args,3)
 def evaluate(self,dna,arms,seeds):
    self.load(dna,arms,seeds)
    self.run(self.L)
    a=self.out.numpy().astype('d')
    assert np.isfinite(a).all() and not a[:,8].any() and not a[:,13].any() and not self.d.overflow.numpy().any(),(a[:,13].sum(),self.d.overflow.numpy().max())
    return a
if __name__=='__main__':
 for name in bodies:
    w=2304
    b=Batch(name,w,2)
    dna=np.random.default_rng(7).normal(0,.28,(w,154)).astype('f');dna[:,20:60]=phi
    t=time.perf_counter()
    a=b.evaluate(dna,np.arange(w)%3,[1,2])
    print(name,time.perf_counter()-t,a.mean(axis=0),a.std(axis=0))
