import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault('OMP_NUM_THREADS','24')
os.environ['OPENBLAS_NUM_THREADS']='1'
import ctypes as ct, numpy as np, time, subprocess, hashlib
from itertools import product
R=Path("results")
F=['front','rear','gain','mask40','mask32','healthy_Quad8','healthy_Crawler6']
ARMS=['B0-Full','B0-NoRefine','B0-NoFeelGate','B0-NoPlastic']
FIELDS=[0,1,2,3,5,6]
SEEDS=list(range(8001,8009))
def check():
 for p in ['initial','inputs','protocol']:
  subprocess.run(['sha256sum','--quiet','-c',p+'.sha256'],check=True)
def streams():
 wx=np.zeros((16,16500,41))
 goals=np.empty((16,2048,2))
 xp=np.zeros((16,16500*8))
 for i in range(16):
  n=(8,6)[i//8];d=3*n+14;s=SEEDS[i%8]
  g=np.random.default_rng(s+20000)
  wx[i,:,:d]=g.normal(size=(16500,d))*.0005
  wx[i,:,d:d+3]=g.normal(size=(16500,3))*.2
  wx[i,1500:3000]*=10
  a,l=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
  goals[i,:,0]=l*np.cos(a);goals[i,:,1]=l*np.sin(a)
  g=np.random.default_rng(60000+s)
  # Independent correlated channel noise, no hand-coded rhythm.
  z=g.normal(size=(16500,n))
  for t in range(1,len(z)): z[t]=.86*z[t-1]+np.sqrt(1-.86**2)*z[t]
  xp[i,:16500*n]=(.32*z).ravel()
 return wx,goals,xp
def ptr(*xs):
 return [None if x is None else ct.c_void_p(x.ctypes.data) for x in xs]
class Runner:
 def __init__(self,name,streams):
  self.lib=ct.CDLL(str(ROOT/'.work'/(name+'.so')))
  assert self.lib.init()==4002000
  self.lib.evaluate.restype=None
  self.data=streams
 def run(self,jobs,w,secs,record=False):
  j=np.ascontiguousarray(jobs,dtype=np.int32)
  w=np.ascontiguousarray(w,dtype=np.float64)
  assert j.shape==(len(j),4) and w.shape[1]==130
  r=np.zeros((len(j),secs,48))
  h=np.zeros((len(j),32),'u1') if record else None
  t=np.zeros(len(j)) if record else None
  self.lib.evaluate(len(j),*ptr(j,*self.data,w),secs,*ptr(r,h,t))
  return r,h,t
def randw(gen,n):
 # Correlated neighboring fields, exchangeable actuator coefficients.
 a=np.arange(8)*np.pi/4
 basis=np.stack([np.ones(8),np.cos(a),np.sin(a),.3*np.cos(2*a),.3*np.sin(2*a)],1)
 w=np.zeros(130)
 w[2:2+16*n]=((basis@gen.normal(size=(5,2*n)))+.12*gen.normal(size=(8,2*n))).ravel()
 return w
def search(runner,progress=True):
 gen=np.random.default_rng(150015)
 start=time.monotonic()
 archive=[];history=[]
 for it in range(24):
  pop=np.zeros((6,24,130))
  for f,field in enumerate(FIELDS):
   n=(8,6)[field in (3,6)]
   for k in range(24):
    if it==0 or k==23:
     p=randw(gen,n)*gen.uniform(.65,1.85)
     p[:2]=[gen.uniform(.7,2.6),gen.uniform(.7,1.2)]
    elif k<4: p=elite[f,k].copy()
    else:
     p=elite[f,gen.integers(4)].copy()
     scale=gen.choice([.12,.27,.5])*(1-.55*it/24)
     p+=scale*randw(gen,n)
     p[:2]=np.clip(p[:2]+scale*gen.normal(size=2)*[.5,.15],[.45,.65],[3.,1.3])
    pop[f,k]=p
  jobs=[(field,s,-1,f*24+k) for f,field in enumerate(FIELDS) for k in range(24) for s in SEEDS[:6]]
  r,_,_=runner.run(jobs,pop.reshape(-1,130),3)
  v=r[:,:,0].sum(1)/.15
  v=np.where(r[:,:,2].min(1)>0,v,-500).reshape(6,24,6)
  fit=np.clip(v,-180,200).mean(2)+.32*np.quantile(v,.2,axis=2)
  ix=np.argsort(-fit,axis=1,kind='stable')[:,:4]
  elite=np.take_along_axis(pop,ix[:,:,None],axis=1)
  archive.append(elite.copy())
  history.append(fit)
  if progress:print('short',it+1,round(time.monotonic()-start,2),np.round(fit.max(1),1),flush=True)
 # Distinct finalists, recent generations first, each on all eight seeds.
 finals=[]
 for f in range(6):
  unique={}
  for genpop in archive[::-1]:
   for p in genpop[f]: unique[p.tobytes()]=p
  finals.append(list(unique.values())[:14])
 finalists=np.stack(finals)
 jobs=[(field,s,-1,f*14+k) for f,field in enumerate(FIELDS) for k in range(14) for s in SEEDS]
 r,_,_=runner.run(jobs,finalists.reshape(-1,130),30)
 v=(r[:,:,0].sum(1)/1.5).reshape(6,14,8)
 up=r[:,:,2].min(1).reshape(v.shape)
 ok=(v>=40)&(up>0)
 rank=ok.sum(2)*1000+np.clip(v,-200,200).mean(2)
 selected=rank.argmax(1)
 if progress:print('long',round(time.monotonic()-start,2),ok.sum(2).max(1),flush=True)
 return dict(weights=finalists[np.arange(6),selected],finalists=finalists,short=np.array(history),speeds=v,up=up,chosen=selected)
def orjobs():
 return [(field,s,-1,f) for f,field in enumerate(FIELDS) for s in SEEDS]
def alljobs():
 return [(field,s,a,0) for a,field,s in product(range(4),range(5),SEEDS)]
def store(name,record):
 r,h,t=record
 np.savez_compressed(R/(name+'.npz'),blocks=r,sha=h,p99=t)
 print(name,'worst p99',t.max(),flush=True)
def main():
 check()
 runner=Runner("b0",streams())
 a=search(runner)
 np.savez_compressed(R/'search.npz',**a)
 o=runner.run(orjobs(),a['weights'],30,True)
 store('oracle_raw',o)
 r=o[0]
 ok=(r[:,:,2].min(1)>0)&(r[:,:,0].sum(1)/1.5>=40)
 print('oracle',ok.reshape(6,8).sum(1),flush=True)
 if ok[:32].sum()>=26:
  store('infant_raw',runner.run(alljobs(),np.zeros((1,130)),330,True))
if __name__=='__main__':main()
