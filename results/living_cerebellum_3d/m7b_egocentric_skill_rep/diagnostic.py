import numpy as np
from pathlib import Path
for d in [Path('dev'),*sorted(Path('dev').glob('v*/'))]:
    if not d.is_dir(): continue
    for name in ['Snake6','Quad8','Hex12','Alien5']:
        files=sorted(d.glob('*_'+name+'.npz'))
        if not files:continue
        a=np.concatenate([np.load(f)['track'] for f in files],axis=2)
        y=np.unwrap(a[:,4],axis=0)
        yaw=np.diff(y,axis=0)
        act=a[1:,3]
        speed=a[:,0].mean(0)*50000
        print(d,name,len(speed),speed.mean().round(1),sum(speed>0),round(a[:,1].mean(),3),*[tuple(np.round([np.mean(act==j),yaw[act==j].mean()*50,a[1:,0][act==j].mean()*50000],2).tolist()) for j in range(3)])
