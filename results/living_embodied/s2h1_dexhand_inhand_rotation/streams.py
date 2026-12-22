import runtime,numpy as np
basis=np.vstack((np.eye(3),-np.eye(3)))
def schedule(seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.permutation(6) for _ in range(6)])[:32].astype('i')
def train_go(seed=32000):
    return np.repeat(basis[schedule(seed)],[500]*12+[150]*20,axis=0).astype('f')
