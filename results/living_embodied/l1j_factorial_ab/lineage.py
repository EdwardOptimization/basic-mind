import numpy as np
import pandas as pd
def lineage(a):
 path=np.load('raw/path_'+a+'.npz')
 t=pd.read_csv('raw/train_'+a+'.csv',float_precision='round_trip')
 c=np.zeros(24);sd=c+.8;vel=c.copy();rng=np.random.default_rng(8821)
 for g in range(24):
  z=rng.normal(size=(8,24))*sd;eps=np.r_[z,-z]
  assert np.allclose(c,path['centers'][g],atol=1e-10) and np.allclose(sd,path['sigmas'][g],atol=1e-10),(a,g)
  assert np.allclose(c+eps,path['pop'][g],atol=1e-10),(a,g,'pop')
  f=t.loc[t.g==g].groupby('i').fitness.first().to_numpy()
  if a=='B':
   c+=.55*eps[np.argsort(-f,kind='stable')[:4]].mean(0);sd*=.975
  else:
   from scipy.stats import rankdata
   ranks=(rankdata(f)-8.5)/16
   grad=(ranks@eps)/8
   vel=.9*vel+.24*grad/(np.linalg.norm(grad)+1e-12)
   vel*=min(1,.46/(np.linalg.norm(vel)+1e-12));c+=vel
   delta=(ranks@(eps*eps-sd*sd))/(16*sd)
   sd=np.clip(sd+np.clip(.55*delta,-.18*sd,.18*sd),.2,1.5)
 assert np.allclose(c,path['centers'][-1],atol=1e-10)
