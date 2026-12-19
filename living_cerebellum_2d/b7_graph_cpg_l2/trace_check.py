from run_b7 import *
from retained import Env
with t.cuda.stream(t.cuda.Stream()):
 for label in labels[-2:]:
  for seed in range(31,36):
    p=Path(f'raw/{seed}_{label}.npz')
    if not p.exists():continue
    d=np.load(p)
    n=int(label[-1])
    env=Env(5000000+1000*seed+n,n,5,tree(n),True)
    vel=[];dx=[];red=[]
    for i,u in enumerate(t.tensor(d['cmd'],device=D)):
        x=env.x.clone()
        z=env.advance(i,u.flatten(0,1)).view(5,24,n,8)
        vel.append(z[...,1]);dx.append((env.x-x).view(5,24))
        red.append((reflex(z)>=.5).float())
    err=np.abs(t.stack(vel).cpu().numpy()-d['speed'])
    print(label,seed,err.max(),np.argwhere(err!=0)[:1],np.max(abs(t.stack(dx).cpu().numpy()-d['dx'])),np.max(abs(t.stack(red).cpu().numpy()-d['red'])),flush=True)
