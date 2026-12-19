import numpy as np
from pathlib import Path
for tag in ('reg','pace','small'):
 for m in ('Quad8','Hex12'):
  paths=[Path(f'{tag}{i}_{m}.npz') for i in (1,2)]
  if not all(p.exists() for p in paths):continue
  ds=[np.load(p) for p in paths]
  x=np.concatenate([d['X'][:,0] for d in ds],1)
  up=np.concatenate([d['root_up'][:,0] for d in ds],1)
  print(tag,m,'late',round((x[-1]-x[350]).mean()/7,3),'whole',round((x[-1]-x[0]).mean()/14,3),'inverted',round((up<0).mean(),3),'best upright 1s',max(np.where(up.reshape(14,50,-1).min(1)>0,np.diff(x[::50],axis=0),0).flatten()))
