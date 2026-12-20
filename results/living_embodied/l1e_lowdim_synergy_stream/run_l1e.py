from common import *
from synergy_stream import Stream
from multiprocessing import Pool
from time import perf_counter_ns
arms=['L1e-StreamDNA','L1e-StreamHand','L1e-Dense1032','Explore-Frozen','Frozen-Base']
stages=dict(healthy=(0,30),noise=(30,60),injury=(60,300),early=(60,80),late=(240,300),immediate=(300,305),recovery=(300,330))
def blocked(*args,**kwargs):raise RuntimeError('forbidden')
def run(pair):
 s,k=pair
 torch.Tensor.backward=torch.autograd.backward=torch.autograd.grad=blocked
 torch.set_grad_enabled(False)
 dna=torch.load('raw/stream_dna.pt',weights_only=True).numpy()
 q=Quad(s);x=q.reset();gate=Gate(8)
 agent=Stream(8,128,basis_load(),s,k==2,dna if k==0 else None,k<3)
 n=16500;noise,f=weather(s,n)
 sub=np.empty((n,4,43));log=np.zeros((n,10));actions=np.empty((n,8),'f');weights=np.zeros((n,40));xi=weights.copy()
 def hook(d,j):
  sub[i,j,:15]=d.qpos;sub[i,j,15:29]=d.qvel;sub[i,j,29:]=d.qacc
 q.hook=hook
 for i in range(n):
  agent.tick()
  a=x+noise[i]
  t=perf_counter_ns()
  h,y=net(a);on=k!=4 and gate.check(a)
  u=agent.act(h,y) if on else np.tanh(y)
  if k!=4:gate.predict(a,u)
  elapsed=perf_counter_ns()-t
  if k in (0,1,3):xi[i]=agent.xi.ravel()
  actions[i]=u
  x,v,c=q.step(u,(1,3) if 3000<=i<15000 else (),f[i])
  old=agent.w
  if on:agent.update(v)
  if k!=2:weights[i]=agent.w.ravel()
  log[i]=v,c,x[24]>.7,on,elapsed,q.pen,np.linalg.norm(agent.w-old),np.linalg.norm(agent.w),*q.goal
 agent.xi.fill(0)
 probe=Quad(s);x=probe.reset();match=True;speed=0
 for j in range(1500):
  h,y=net(x+noise[j]);u=agent.act(h,y) if gate.mask.any() else np.tanh(y)
  x,v,_=probe.step(u,force=f[j]);speed+=v
  match &= u.tobytes()==actions[j].tobytes() and probe.d.qpos.tobytes()==sub[j,-1,:15].tobytes() and probe.d.qvel.tobytes()==sub[j,-1,15:29].tobytes()
 print(s,k,[round(log[a*50:b*50,0].mean()*1000,2) for a,b in stages.values()],log[:3000,3].sum(),log[3000:15000,3].sum(),log[15000:,3].sum(),log[:,5].max(),match,flush=True)
 if s>100:np.savez(f'raw/{s}_{k}.npz',log=log,sub=sub,actions=actions,weights=weights,xi=xi,probe=[speed/1500,match])
if __name__=='__main__':
 import sys
 formal='formal' in sys.argv
 if formal:
  for file,digest in json.load(open('frozen.json'))['hashes'].items():assert sha(file)==digest
  assert not list(Path('raw').glob('1??_*.npz'))
 with Pool(10) as p:p.map(run,[(s,k) for s in (range(101,111) if formal else [1,2]) for k in range(5)],chunksize=1)
