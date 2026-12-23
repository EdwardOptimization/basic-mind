import numpy as np
from pathlib import Path
import hashlib
bodies=['quad','crawler']
names=[a+str(s) for a in 'ABC' for s in (101,202,303)]
phi=np.fromfile('raw/phi.bin','<f4')
assert phi.shape==(40,)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def schedule(seed,delay=125,control='normal'):
 rng=np.random.default_rng(seed)
 q,r=np.linalg.qr(rng.normal(size=(10,10)))
 q*=np.sign(np.diag(r))
 assert np.max(abs(q@q.T-np.eye(10)))<1e-14
 data=[]
 for d in np.concatenate([rng.permutation(6),rng.permutation(6)]):
    a=np.zeros((65,32),'f')
    a[:,:10]=q[d];a[:,22+d//2]=1-2*(d%2)
    a[:,30]=1
    data.append(a)
 for i in range(3):
    a=np.zeros((50,32),'f')
    a[:10,:10]=q[rng.integers(6)]
    a[15:25,:10]=q[7];a[30:,:10]=q[6]
    a[[14,24,29],25]=-1;a[[39,49],25]=1
    data.append(a)
 for a in data:
    a[:,26]=float(control!='NoPlastic')
    a[:,10:22]=rng.normal(size=(len(a),12)) if a[0,26] else 0
 for i,d in enumerate([0,1,2,3,4,5,8,9]):
    g=25+delay
    a=np.zeros((g+175,32),'f')
    a[:25,:10]=q[d^int(control=='WrongCue' and i<6)]
    a[85:105,:10]=q[7];a[g:g+20,:10]=q[6]
    a[g,27]=2
    a[:,28]=i;a[:g,29]=1 if i<6 else 3
    a[g:,29]=a[0,29]+1
    data.append(a)
 for a in data:a[0,27]=1
 return np.concatenate(data)
POP=256
WORLDS=4
def fitness(arr):
 k,s,r,o,u=np.moveaxis(arr,-1,0)
 gate=u**3*(.2+.8*r)/((1+20*s)*(1+20*o))
 return np.where(k>=0,k*gate,k/np.maximum(gate,1.e-6))
