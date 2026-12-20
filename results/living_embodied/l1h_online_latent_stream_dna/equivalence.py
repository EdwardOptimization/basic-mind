from engine import *
for policy in (True,False):
 for s in range(10):
  x=np.random.default_rng(s).normal(size=38 if policy else 46).astype('f')
  h,y=net(x,'actor' if policy else 'pred')
  g,w=np.empty_like(h),np.empty_like(y)
  lib.runnet(pointer(x),pointer(g),pointer(w),int(policy))
  print(abs(h-g).max(),abs(y-w).max())
