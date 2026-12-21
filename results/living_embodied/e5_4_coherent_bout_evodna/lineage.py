"""Independent reconstruction of proposals, ES updates and all 16 finalist positions."""
from params import *
def reconstruct():
 sig=np.array([0.]*8+[.33,.33,.4,.4,.39,.44,.4,.65,.4,.55,.5,.55,.55,.55,.48,.10,.55,.3,.7,.035,.25,.6,.6,.65,.65,.32])
 def decode(v):
  x=center*np.exp(np.minimum(2,np.maximum(-2,v))*sig)
  x[...,12]=np.maximum(40,np.minimum(x[...,12],150))
  for i,u in {23:.99,27:.996,28:1.,33:1.}.items():x[...,i]=np.minimum(x[...,i],u)
  return x.astype(np.float32)
 n=0
 for r in (1,2):
  for group in ('Bout-Full','Bout-NoRatchet'):
   name=f'{group}_r{r}'
   loc=np.zeros(34);step=loc.copy();sd=np.full(34,.19);pool=[]
   for j in range(1,41):
    z=np.random.default_rng(940000+100*r+j).normal(size=(48,34))
    z=np.vstack((z,-z))
    d=decode(loc+sd*z)
    with np.load(f'raw/{name}_{j:02}.npz') as f:
     assert np.array_equal(f['dna'],d)
     m=f['metrics']
    def rank(i):
     v=m[i]
     good=sum(int(u[1]+u[2]>0)+int(u[6]>0 and u[7]>200) for u in v)
     return good,-sum(u[4]+2*u[5]+u[3]*.25 for u in v if u[6]>0),i
    elite=sorted(range(96),key=rank)[:12]
    w=np.log(12.5/np.arange(1,13));w=w/w.sum()
    direction=w@z[elite]
    step=.8*step+.048*direction/max(1e-8,np.linalg.norm(direction))
    step*=.12/max(.12,np.linalg.norm(step))
    loc=(loc+step).clip(-1.25,1.25)
    sd=(sd*np.exp(.055*(w@(z[elite]**2-1)).clip(-1,1)-.004)).clip(.05,.4)
    if j%5==3:pool.extend([decode(loc),d[elite[0]]])
    n+=len(d)
   assert np.array_equal(np.load(f'raw/{name}_41.npz')['dna'],np.array(pool))
 return dict(candidate_dna=n,finalists=64)
if __name__=='__main__':print(reconstruct())
