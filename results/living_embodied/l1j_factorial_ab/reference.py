from guard import *
seen=install(True)
import numpy as np, json, csv
# Import only inside this process. Keep bytecode and all caches local.
sys.path.insert(0,str(EXT))
from common import Quad,net,Gate,weather
from synergy_stream import Stream
basis=dict(np.load(EXT/'raw/healthy_basis.npz'))
def life(s):
 q=Quad(s);x=q.reset();sensor,wind=weather(s,16500)
 gate=Gate(8);brain=Stream(8,128,basis,s)
 z=np.zeros((16500,24));mx=0.;n=0
 def check(d,i):
  nonlocal mx,n
  mx=max(mx,abs(d.qfrc_actuator[7]),abs(d.qfrc_actuator[9]));n+=2
 q.hook=check
 for t in range(16500):
  obs=x+sensor[t];h,y=net(obs);base=np.tanh(y);awake=gate.check(obs)
  inj=3000<=t<15000;probe=13500<=t<15000
  w=brain.w.copy()
  if awake:
   if probe:brain.xi=np.zeros_like(w)
   else:brain.tick()
   u=brain.act(h,y)
  else:u=base
  gate.predict(obs,u)
  x,v,c=q.step(u,(1,3) if inj else (),wind[t],audit=inj)
  if awake and not probe:brain.update(v)
  z[t,:8]=v*1000,awake,c,q.d.xmat[1,8],np.any(brain.w!=w),np.any(u!=base),*q.d.qpos[:2]
  z[t,8:16]=u
 assert mx==0 and n==96000
 return z
if __name__=='__main__':
 formal=sys.argv[1]=='formal'
 if formal:assert pathlib.Path('LOCK.md').exists()
 seeds=range(501,517) if formal else range(101,109)
 import concurrent.futures as cf
 with cf.ProcessPoolExecutor(8) as pool:
  for s,z in zip(seeds,pool.map(life,seeds)):
   np.save('raw/'+('front' if formal else 'dev')+f'_L1e-HandRef_{s}.npy',z)
 pathlib.Path('raw/'+sys.argv[1]+'_reference.json').write_text(json.dumps(sorted(seen)))
