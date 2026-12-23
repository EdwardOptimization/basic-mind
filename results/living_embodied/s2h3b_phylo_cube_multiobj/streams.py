import runtime,numpy as np
basis=np.vstack((np.eye(3),-np.eye(3)))
def schedule(seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.permutation(6) for _ in range(5)]).astype('i')
def train_go(seed=188000):
    return np.repeat(basis[schedule(seed)],[400]*12+[150]*18,axis=0).astype('f')

def balance(x):
    x=np.maximum(0.,x)
    return np.where(x.max(-1)==0,0.,np.cbrt(np.prod(x+.05,axis=-1))-.05)
def breakdown(k,ids):
    a=np.stack([np.mean(k,axis=-1,where=(ids%3==i)) for i in range(3)],axis=-1)
    return np.concatenate([a,balance(a)[...,None]],-1)
