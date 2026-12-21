import ctypes as ct, csv, sys, time, hashlib, subprocess
from pathlib import Path
import numpy as np
from functools import lru_cache

tests=['front','rear','gain','crawler']
arms=['E3','E1c','Explore-Frozen','Frozen-Base']
header='test,seed,arm,gain,mask,start,branch,sum_v,caps,low,sublow,active,writes,diff,silent,last_ms,torque,checks,w_l1,clock'
times='test,seed,arm,gain,n,n_active,all_p99_ms,active_p99_ms'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weather(first,count,n,T=16500):
    assert T==16500 and any(lo<=first<=first+count-1<=hi for lo,hi in [(1001,1160),(1501,1516),(3001,3008),(3201,3224)])
    D=n*3+14
    wx=np.empty((count,T,D+3))
    goals=np.empty((count,2048,2))
    z=np.empty((count,T,n,18),'f')
    for i,s in enumerate(range(first,first+count)):
        gen=np.random.default_rng(20000+s)
        for j,k in ((0,16500),(16500,T)):
            wx[i,j:k,:D]=gen.normal(size=(k-j,D))*.0005
            wx[i,j:k,D:]=gen.normal(size=(k-j,3))*.2
        wx[i,1500:3000]*=10
        a,l=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
        goals[i]=np.column_stack((l*np.cos(a),l*np.sin(a)))
        z[i]=np.random.default_rng(50000+s).standard_normal((T,n,18),dtype=np.float32)
    return wx,goals,z
anchor='../e3_scale500k_multimorph/raw/evo_dna_500k.npz'
e3=np.load(anchor)['dna']
def ptr(*xs):
 assert all(x.flags.c_contiguous for x in xs)
 return [x.ctypes.data for x in xs]
def check(name='locked'):
 subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
