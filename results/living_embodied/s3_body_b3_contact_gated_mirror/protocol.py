import numpy as np,ctypes as ct,time,hashlib,json,subprocess
from pathlib import Path
from pgpe import PGPEClipUp,PGPEClipUpConfig
phi=np.fromfile('raw/phi.bin','<f4')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert phi.shape==(40,) and sha('raw/phi.bin')=='d9a1a4d99d5eb851e2f5d5bbf0267af5efa01bc4a7f8c1b263443454691acf1c'
train=dict(quad=8,crawler=6,Sphere16=16,RoundedCube20=20)
lines=[(a,s) for a in (0,1) for s in (101,202,303)]
names=['AB'[a]+str(s) for a,s in lines]
def length(n):return 3300 if n>=16 else 3450
def samples():return ask(opt(777,192))[0]
def schedule(seed,n,control=False):
 rng=np.random.default_rng(seed)
 width=4 if n>=16 else 2
 cut=rng.integers(n//width)*width
 T=length(n);inj=T-1500
 a=np.zeros((T,32),'f')
 def cycle(start,duration,order):
    for i,d in enumerate(order):
        a[start+i*duration:start+(i+1)*duration,d//2]=1-2*(d%2)
 cycle(0,200,rng.permutation(6))
 cycle(1200,100,rng.permutation(6))
 order=rng.permutation(6)
 for t in (inj,inj+750):cycle(t,125,order)
 if control:a[1200:inj+100,:3]=a[1199,:3]
 a[:,3:3+n]=rng.normal(size=(T,n))
 a[:,31]=cut
 return a
def fitness(x):
 s=x[...,2]**3*(x[...,0]+.7*x[...,4])
 s[:2]+=x[:2,...,2]**3*x[:2,...,0]*(.5*np.exp(-5*x[:2,...,1])-.5)
 l,h=np.clip([s[:2].mean((0,-1))/.06,s[2:].mean((0,-1))/.15],-1,3)
 return .5*(l+h)*np.where(l+h>0,.25+.75*np.sqrt(l.clip(0)*h.clip(0)),1)
def opt(seed,pop):
 return PGPEClipUp(PGPEClipUpConfig(dim=36,pop_size=pop,seed=seed))
def ask(o):
 if o.gen==25 and o.cfg.dim==36:
    o.cfg.dim=76
    o.mu=np.r_[phi.astype(float),o.mu]
    o.sigma=np.r_[np.full(40,.03),o.sigma]
    o.vel=np.r_[np.zeros(40),o.vel]
    o.cfg.min_sigma=np.r_[np.full(40,.005),np.full(36,o.cfg.min_sigma)]
    o.cfg.max_sigma=np.r_[np.full(40,.08),np.full(36,o.cfg.max_sigma)]
 p,e=o.ask()
 return (np.column_stack((np.tile(phi,(len(p),1)),p)) if o.gen<25 else p),p,e
def ptr(a):return ct.c_void_p(a.ctypes.data)
