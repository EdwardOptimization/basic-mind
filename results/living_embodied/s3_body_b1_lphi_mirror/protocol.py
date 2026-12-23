import numpy as np,ctypes as ct,time,hashlib,json,subprocess
from pathlib import Path
from pgpe import PGPEClipUp,PGPEClipUpConfig
phi=np.fromfile('raw/phi.bin','<f4')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert phi.shape==(40,) and sha('raw/phi.bin')=='d9a1a4d99d5eb851e2f5d5bbf0267af5efa01bc4a7f8c1b263443454691acf1c'
train=['quad','crawler']
lines=[(a,s) for a in (0,1) for s in (101,202,303)]
names=['AB'[a]+str(s) for a,s in lines]
def schedule(seed,n,steps=4200):
 rng=np.random.default_rng(seed)
 cut=rng.integers(n//2)*2
 a=np.zeros((steps,32),'f')
 def cycle(start,duration,order):
    for i,d in enumerate(order):
        a[start+i*duration:start+(i+1)*duration,d//2]=1-2*(d%2)
 cycle(0,300,rng.permutation(6))
 cycle(1800,125,rng.permutation(6))
 order=rng.permutation(6)
 for t in range(2700,steps,750):cycle(t,125,order)
 a[:,3:3+n]=rng.normal(size=(steps,n))
 a[:,31]=cut
 return a
def fitness(x):
 k,stop,u,l=x[...,0],x[...,1],x[...,2],x[...,4]
 return u**3*(np.where(k<=0,k,k*(.5+.5*np.exp(-5*stop)))+.8*l)
def opt(seed,pop):
 return PGPEClipUp(PGPEClipUpConfig(dim=32,pop_size=pop,seed=seed))
def ask(o):
 if o.gen==25 and o.cfg.dim==32:
    o.cfg.dim=72
    o.mu=np.r_[phi.astype(float),o.mu]
    o.sigma=np.r_[np.full(40,o.cfg.init_sigma),o.sigma]
    o.vel=np.r_[np.zeros(40),o.vel]
 p,e=o.ask()
 return (np.column_stack((np.tile(phi,(len(p),1)),p)) if o.gen<25 else p),p,e
def ptr(a):return ct.c_void_p(a.ctypes.data)
