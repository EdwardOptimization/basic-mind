from guard import *
seen=install()
import numpy as np,ctypes as ct,functools,hashlib
T=16500
D=24
FRONT=10
keys='healthy early late pure captures injured survival_ticks updates healthy_diff storm switch_ms silent_diff probe_updates active max_tau tau_n fall health_fall p99_us weight_sq'.split()
model=np.fromfile('raw/model.bin','f')
assert len(model)==32250
lib=ct.CDLL('./raw/pool.so')
lib.batch.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6
lib.batch.restype=None
@functools.lru_cache(32)
def stream(seed):
 assert 1<=seed<=24 or 101<=seed<=108 or (pathlib.Path('LOCK.md').exists() and 501<=seed<=516)
 r=np.random.default_rng(seed);ang,dist=r.random((T,2)).T;ang=ang*2*np.pi-np.pi;dist=.6+.4*dist
 goals=np.c_[np.cos(ang)*dist,np.sin(ang)*dist]
 r=np.random.default_rng(20000+seed);k=np.ones((T,1));k[1500:3000]=10
 x=(r.normal(size=(T,38))*.0005*k).astype('f');wind=r.normal(size=(T,3))*.2*k
 ou=np.random.default_rng(50000+seed).standard_normal((T,40)).astype('f')
 buf=b''.join(a.tobytes() for a in (goals,wind,x,ou))
 return np.frombuffer(buf,np.uint8),hashlib.sha256(buf).hexdigest()
def batch(jobs,record=False,threads=28):
 # job = seed, mask, mode (0 adaptive 1 explore 2 base), dual, DNA, [shadow]
 streams=[stream(int(j[0]))[0] for j in jobs]
 ptrs=np.array([a.ctypes.data for a in streams],np.uintp)
 cfg=np.array([[j[1],j[2],j[3],j[5] if len(j)>5 else 0,0,0] for j in jobs],np.int32)
 dna=np.ascontiguousarray([j[4] for j in jobs],np.float32);n=len(jobs)
 assert dna.shape==(n,D)
 out=np.zeros((n,24));trace=np.empty((n,T,24)) if record else None
 lib.batch(n,min(threads,n),*(a.ctypes.data if a is not None else None for a in (model,ptrs,cfg,dna,out,trace)))
 assert np.isfinite(out).all()
 return [dict(zip(keys,row)) for row in out],trace
if __name__=='__main__':
 import time
 t=time.time();jobs=[(i,10,0,b,np.zeros(D)) for b in [0,1] for i in range(1,17)]
 rows,_=batch(jobs,True);print('seconds',time.time()-t)
 for i,r in enumerate(rows):print(i,*(round(x,2) for x in r.values()))
