"""Compact completed generation records without altering any inputs to selection."""
from pathlib import Path
import numpy as np, hashlib,os,sys,time
keep=[1,2,3,4,5,6,7,10,11,13,15,18,19,20,23,27]
def compact(p):
 with np.load(p) as f:
  if 'kept' in f:return
  x=dict(f)
 a=x.pop('out');dna=x.pop('dna')
 u=a[:,:,keep].copy()
 assert not a[:,:,[11,18,20,27]].any() and a[:,:,19].max()<1e-6
 x.update(kept=u,cols=keep,elite=dna[x['order'][0]],dna_hash=hashlib.sha256(dna.tobytes()).hexdigest(),
  full_hash=hashlib.sha256(a.tobytes()).hexdigest())
 tmp=Path(f'tmp/c{os.getpid()}.npz')
 np.savez_compressed(tmp,**x)
 with np.load(tmp) as f:
  for k,v in x.items():assert np.array_equal(f[k],v)
 os.replace(tmp,p)
if __name__=='__main__':
 seen=set()
 while True:
  for p in sorted(Path('raw').glob('*_g??.npz')):
   if p not in seen:
    compact(p);seen.add(p)
  if len(sys.argv)==1 or Path(sys.argv[1]).exists():break
  time.sleep(6)
