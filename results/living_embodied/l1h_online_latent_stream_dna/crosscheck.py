"""Post-lock independent audit only. Compute paired tests from raw velocities and capture flags."""
from guard import *
import numpy as np,csv,itertools
from scipy.stats import ttest_rel,rankdata
def values(a):
 return [a[12000:15000,0].sum()/3,a[12000:15000,2].sum(),a[13500:15000,0].sum()/1.5,a[4500:6000,0].sum()/1.5]
def rank_dp(d):
 z=d[d!=0]
 ranks=(rankdata(abs(z))*2).astype(int)
 k=abs((np.sign(z)*ranks).sum())
 mass=np.array([1],dtype=np.int64)
 for r in ranks:mass=np.pad(mass,(0,2*r))+np.pad(mass,(2*r,0))
 return mass[abs(np.arange(len(mass))-ranks.sum())>=k].sum()/2**len(z)
def adjust(ps):
 return np.array([max(min(1,sum(u>=v for u in ps)*v) for v in ps if v<=p) for p in ps])
a=np.array([values(t) for t in np.load('raw/formal.npy',mmap_mode='r')])
h=np.array([values(t) for t in np.load('raw/hand.npy',mmap_mode='r')])
f,e,r,b=a[:64].reshape(16,4,4).transpose(1,2,0)
m,n,_=a[64:].reshape(16,3,4).transpose(1,2,0)
pairs=[(f[0],e[0]),(f[1],e[1]),(f[2],b[2]),(f[0],f[3]),(f[0],r[0]),(f[2],r[2]),(f[0],h[:,0]),(f[2],h[:,2]),(m[0],n[0]),(m[2],n[2])]
t=[ttest_rel(x,y).pvalue for x,y in pairs];w=[rank_dp(x-y) for x,y in pairs]
print(np.round(np.column_stack(([np.mean(x-y) for x,y in pairs],t,w,adjust(t),adjust(w))),5))
if P('results/contrasts.csv').exists():
 with open('results/contrasts.csv') as fd:rows=list(csv.DictReader(fd))
 for k,v in zip(['diff','p_t','p_w','holm_t','holm_w'],[[np.mean(x-y) for x,y in pairs],t,w,adjust(t),adjust(w)]):
  assert np.allclose([float(x[k]) for x in rows],v,rtol=0,atol=1e-10)
 print('Independent tests PASS')
