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
 for d in rng.permutation(6):
    a=np.zeros((300,32),'f')
    a[:,22+d//2]=1-2*(d%2)
    a[:,30]=1
    a[200:,31]=1
    noise=rng.normal(size=(300,12))
    if control!='NoPlastic':a[:,10:22]=noise
    data.append(a)
 for i,d in enumerate(rng.permutation(6)):
    a=np.zeros((120,32),'f')
    a[:100,:10]=q[d]
    a[100:,:10]=q[6+i%2]
    a[:,22+d//2]=1-2*(d%2)
    a[:100,30]=2
    a[100:,30]=3
    data.append(a)
 for d in rng.permutation(6):
    a=np.zeros((75,32),'f')
    a[:15,:10]=q[d];a[25:35,:10]=q[7];a[50:70,:10]=q[6]
    a[[14,24,34,49],25]=-1;a[[59,74],25]=1
    data.append(a)
 for a in data:a[:,26]=float(control!='NoPlastic')
 for i,d in enumerate([0,1,2,3,4,5,8,9]):
    g=25+delay
    a=np.zeros((g+175,32),'f')
    a[:25,:10]=q[(d+2)%6 if control=='WrongCue' and i<6 else d]
    a[60:80,:10]=q[7];a[g:g+20,:10]=q[6]
    a[g,27]=2
    a[:,28]=i;a[:g,29]=1 if i<6 else 3
    a[g:,29]=a[0,29]+1
    data.append(a)
 for a in data:a[0,27]=1
 return np.concatenate(data)
POP=192
WORLDS=4
def fitness(arr):
 k,s,w,o,u=np.moveaxis(arr,-1,0)
 mod=.25+.75*np.exp(-8*s)*(.30+.70*np.exp(-8*o))
 return u**3*(.15*np.maximum(0.,w)+np.where(k>0,k*mod,k))
