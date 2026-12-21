import os,ctypes as ct,types,sys,numpy as np,csv,hashlib
from pathlib import Path
A=Path('../e4_0_causal_fork_and_rank_audit')
B=Path('../e3_scale500k_multimorph')
dna=np.fromfile('raw/panel.bin','<f4').reshape(32,52)
for i,r in enumerate(csv.DictReader((A/'results/candidates.csv').open())):
 assert int(r['id'])==i and r['sha256']==hashlib.sha256(dna[i]).hexdigest()
def sim(n):
 code=(B/f'sim{n}.py').read_text()
 code=code[:code.index('lib=ct.CDLL')]+code[code.index('def ptr'):code.index('def run(')]
 code=code.replace('set(range(1,25)) | set(range(101,109))','set(range(1,33))').replace('np.random.default_rng(20000 + s)','rng(s,20000)').replace('np.random.default_rng(50000 + s)','rng(s,50000)').replace('np.random.default_rng(s)','rng(s,0)')
 mod=types.ModuleType(f'sim{n}');sys.modules[mod.__name__]=mod
 mod.rng=lambda s,off:np.random.default_rng(s+off if s<=8 else np.random.SeedSequence([s-8+off,4007]))
 exec(code,mod.__dict__)
 return mod
def engine(n):
 m=sim(n)
 g=types.ModuleType(f'gpu{n}');g.__file__=str(B/f'gpu{n}.py')
 exec(Path(g.__file__).read_text(),g.__dict__)
 return g
def cfg(n,S):
 a=np.ones((S,3));a[:,0]=10 if n==8 else [10,2,40,32,10,8,40,32]*(S//8)
 return a
if __name__=='__main__':
 assert len(os.sched_getaffinity(0))<=2
 for n in [6,8]:
  w,g,z=sim(n).weather([1],16500)
  lib=ct.CDLL(f'./tmp/record{n}.so')
  assert lib.init()==0
  a=np.zeros((2,6000,7*n+41))
  for i,mask in enumerate([0,10]):
   args=[dna[16].astype('d'),w,g,z,a[i]]
   lib.record(mask,*[ct.c_void_p(x.ctypes.data) for x in args])
  assert np.isfinite(a).all()
  assert np.array_equal(a[:,:,n:n+3],np.repeat(w[:,:1500,-3:].astype('f'),4,axis=1).repeat(2,axis=0))
  assert (a[:,1:,n+3:2*n+10]==a[:,:-1,4*n+24:5*n+31]).all()
  print(n,a[:,0,-4:],a[:,-1,-4:])
  np.save(f'tmp/cpp{n}',a)
  np.savez_compressed(f'results/inputs{n}',ctrl_force=a[:,::4,:n+3].astype('f'))
