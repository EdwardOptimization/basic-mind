from shared import *
def sample(g,m):
 r=np.random.default_rng(72100+g)
 ix=r.choice(16,8,replace=False)
 eps=r.standard_normal((128,52))
 sigma=.24*(.42**((g-1)/63))
 return ix,eps,(m+sigma*np.vstack([eps,-eps])).astype('f')
def step(m,v,eps,x):
 # physical distance in metres plus 0.05 m per second of upright survival
 food=(x[:,:,5]*.11+x[:,:,11]*.001).mean(1)
 violation=(x[:,:,14]+x[:,:,7]+np.maximum(0,x[:,:,8]/20-10)*(1-x[:,:,10])).mean(1)
 order=np.lexsort((food,-np.log1p(violation)))
 utility=np.empty(256)
 utility[order]=np.linspace(-.5,.5,256)
 grad=(utility[:128]-utility[128:])@eps
 v=.85*v+.095*grad/max(np.linalg.norm(grad),1e-20)
 v*=min(1,.19/max(1e-20,np.linalg.norm(v)))
 return m+v,v,food,violation
