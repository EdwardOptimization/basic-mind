import runtime
import numpy as np
SLOPE=2.5
def sequence(seed,probe=False,slope=SLOPE):
    rng=np.random.default_rng(250000+seed)
    if probe:
        # Oblique triples with all components nonzero. Independent of examination.
        a=np.arange(12)*np.pi/6+.17
        dirs=np.stack([np.cos(a),np.sin(a),.72*(-1.)**np.arange(12)],1)
        dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
    else:
        dirs=np.vstack([np.eye(3),-np.eye(3)])
    states=np.array([[*(d*[.22,.22,.16]),0.,s] for s in (0.,slope,-slope) for d in dirs])
    if probe:return rng.permutation(states)
    return np.concatenate([rng.permutation(states),rng.permutation(states),rng.permutation(states)[:12]])
def gpu_data(g):
    wx=np.zeros((2,9750,65),'f')
    go=np.zeros((2,9750,3),'f')
    for i in range(2):
        seed=1000+500*i+g
        seq=np.repeat(sequence(seed),[375]*18+[100]*30,axis=0)
        wx[i,:,50:62]=np.random.default_rng(20000+seed).normal(size=(9750,12))
        wx[i,:,62:64]=seq[:,3:]
        go[i]=seq[:,:3]
    return wx,go
