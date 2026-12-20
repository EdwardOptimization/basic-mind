import numpy as np,ctypes as ct,importlib,json
from pathlib import Path
def align(N,d,seed):
 sim=importlib.import_module(f'sim{N}')
 gpu=importlib.import_module(f'gpu{N}')
 w,g,n=sim.weather([seed],16500)
 dna=d.astype('d');st=np.zeros((16500,sim.D+1),'f')
 cpu=np.empty((16500,gpu.W),'f')
 raw=np.fromfile('raw/net.bin' if N==8 else 'raw/crawler.bin','f')
 def ptrs(*a):return [ct.c_void_p(i.ctypes.data) for i in a]
 sim.lib.stimulus(*ptrs(w,g,n,dna,st))
 sim.lib.production_reference(*ptrs(raw,dna,st,n,cpu))
 cuda=gpu.align(d,st,gpu.events([seed],16500)[0])
 diff=abs(cpu-cuda)
 assert np.isfinite(diff).all()
 return dict(body=N,seed=seed,frames=len(st),active=int((cpu[:,N]>0).sum()),max_error=float(diff.max()),action=float(diff[:,:N].max()),gate=float(diff[:,N].max()),cells=float(diff[:,N+1:].max()))
if __name__=='__main__':
 import sim6 as c,sim8 as q
 d=q.decode(np.zeros(52))
 result={}
 for k in [2,8,32,10,40]:
  a=c.run(d,range(1,9),mode=2,cfg=[[k,1,1]]*8)[0]
  result[k]=a.tolist()
  print(k,a[:,[0,6,8,10,12,17]].mean(0),a[:,12].min(),flush=True)
 Path('raw/birth.json').write_text(json.dumps(result))
 for b in (8,6):print(align(b,d,1),flush=True)
