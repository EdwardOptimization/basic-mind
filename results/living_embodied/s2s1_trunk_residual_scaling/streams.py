import runtime
import numpy as np

def sequence(seed,mode='train'):
    rng=np.random.default_rng(150000+seed)
    axes=np.array([[1.,0],[-1.,0],[0,1.],[0,-1.]])
    heads=axes[[0,2,1,3]]
    if mode=='probe':
        angle=np.deg2rad([15,60,105,150,195,240,285,330])
        heads=np.c_[np.cos(angle),np.sin(angle)]
        ix=rng.permutation(32)
    elif mode=='train':
        ix=np.r_[rng.permutation(16),rng.permutation(np.r_[np.arange(16),rng.choice(16,14,replace=False)])]
    else:
        raise ValueError(mode)
    return np.c_[.22*heads[ix//4],2.*axes[ix%4]]

def gpu_data(g):
    wx=np.zeros((2,9000,65),'f')
    go=np.zeros((2,9000,3),'f')
    for i in range(2):
        seed=1000+500*i+g
        seq=np.repeat(sequence(seed),[375]*16+[100]*30,axis=0)
        wx[i,:,50:62]=np.random.default_rng(20000+seed).normal(size=(9000,12))
        wx[i,:,62:64]=seq[:,2:]
        go[i,:,:2]=seq[:,:2]
    return wx,go
