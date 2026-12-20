import eval_g4c as e,verify as v
from pathlib import Path
import numpy as np
e.path=v.path=lambda i,n,s:f'cache/test{i}.npz'
for i in [0,3,4]:
 # use dev physical key 801, offset cancelled
 Path(f'cache/test{i}.npz').unlink(missing_ok=True)
 e.run((i,8,801-800000,True))
 print(v.replay((i,8,801-800000))[:3])
