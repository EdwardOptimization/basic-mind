import numpy as np, mujoco as mj
from quad_env import Quad
TRAIN=tuple(range(1,17))
DEV=(101,102,103,104)
BAD=(1,3)
def create(seed,training=False):
    assert seed in (TRAIN if training else DEV)
    q=Quad(seed)
    q.reset(birth=training)
    # On training worlds only, invert a random subset of command polarities.
    q.sign=np.ones(8)
    if training:
        q.sign[np.random.default_rng(8600+seed).random(8)<.18]=-1
    return q

def invert(q):
    d,m=q.d,q.m
    mj.mj_forward(m,d)
    yaw=np.arctan2(d.xmat[1,3],d.xmat[1,0])
    d.qpos[3:7]=[0,np.cos(yaw/2),np.sin(yaw/2),0]
    d.qvel[:]=0
    d.qacc_warmstart[:]=0
    d.qpos[2]=.050
    mj.mj_forward(m,d)
    assert d.ncon==0 and d.xmat[1,8]<-.999999
    return d.ncon
