import numpy as np,ctypes as ct,time,hashlib,json,subprocess
from pathlib import Path
from pgpe import PGPEClipUp,PGPEClipUpConfig
phi=np.fromfile('raw/phi.bin','<f4')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert phi.shape==(40,) and sha('raw/phi.bin')=='d9a1a4d99d5eb851e2f5d5bbf0267af5efa01bc4a7f8c1b263443454691acf1c'
train=dict(quad=8,crawler=6)
lines=[(a,s) for a in (0,1) for s in (101,202,303)]
names=['AB'[a]+str(s) for a,s in lines]
def length(n):return 5700
def samples():return ask(opt(777,384))[0]
def schedule(seed,n,control=False,T=5700):
 rng=np.random.default_rng(seed)
 cut=rng.integers(n//2)*2
 a=np.zeros((max(T,7200),32),'f')
 def bout(t,d,k):
    if k<6:a[t:t+d,k//2]=1-2*(k%2)
    elif k>6:a[t:t+d,k-4]=1
    return t+d
 t=0
 for k in rng.permutation(9):t=bout(t,375 if k<6 else 150 if k==6 else 300,k)
 assert t==3000
 order=rng.permutation(6)
 for k in [*order,6,7,8]:t=bout(t,125 if k<6 else 150,k)
 assert t==4200
 order=rng.permutation(6)
 for _ in range(4):
    for k in order:t=bout(t,125,k)
 if control:a[4050:4300,:5]=a[4200,:5].copy()
 a[:,5:5+n]=rng.normal(size=(len(a),n))
 tilt=np.random.default_rng([seed,462])
 angle=np.deg2rad(tilt.uniform(-4,4))
 az=tilt.uniform(0,2*np.pi)
 a[:3000,28]=np.sin(angle)*np.cos(az)
 a[:3000,29]=np.sin(angle)*np.sin(az)
 a[:3000,30]=np.cos(angle)
 a[3000:,30]=1
 a[:,31]=cut
 return a[:T].copy()
def fitness(x):
 run=x[...,0]*(.15+.85*np.exp(-12.*x[...,1]))
 bonus=1+.30*np.tanh(x[...,6].clip(0)/40)+.30*np.tanh(x[...,7].clip(0)/25)
 return (x[...,2]**3*(np.where(run>0,run*bonus,run)+.75*x[...,4])).mean((0,-1))
def opt(seed,pop):
 return PGPEClipUp(PGPEClipUpConfig(dim=48,pop_size=pop,seed=seed))
def ask(o):
 if o.gen==25 and o.cfg.dim==48:
    o.cfg.dim=88
    o.mu=np.r_[phi.astype(float),o.mu]
    o.sigma=np.r_[np.full(40,.03),o.sigma]
    o.vel=np.r_[np.zeros(40),o.vel]
    o.cfg.min_sigma=np.r_[np.full(40,.005),np.full(48,o.cfg.min_sigma)]
    o.cfg.max_sigma=np.r_[np.full(40,.08),np.full(48,o.cfg.max_sigma)]
 p,e=o.ask()
 return (np.column_stack((np.tile(phi,(len(p),1)),p)) if o.gen<25 else p),p,e
def ptr(a):return ct.c_void_p(a.ctypes.data)
