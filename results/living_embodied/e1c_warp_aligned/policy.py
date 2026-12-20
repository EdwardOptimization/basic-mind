import numpy as np

GEN, POP = 256, 192
TRAIN=tuple(range(1,17))
VALID=tuple(range(17,25))
def init():
    z=np.zeros(52,'f')
    return z,z.copy(),np.full_like(z,.36)

def propose(rng):
    e=rng.standard_normal((POP//2,52),dtype='f')
    return np.vstack((e,-e))

def advance(state,eps,order):
    center,velocity,sd=state
    # Always use a full truncation set, ordered by feasibility first.
    w=np.log(12.5/np.arange(1,13,dtype='f'))
    w/=w.sum()
    z=eps[order[:12]]
    v=w@z
    v=.82*velocity+.073*v/max(1e-8,np.linalg.norm(v))
    v*=.16/max(.16,np.linalg.norm(v))
    sd=sd*np.exp(.065*np.clip(w@(z*z-1),-1,1)-.002)
    return np.clip(center+v,-3,3),v,np.clip(sd,.06,.6)

def physical(a):
    live=a[...,10]==0
    # Preserve raw readings separately. A fall earns zero in all injury windows.
    return np.where(live[...,None],a[...,[6,7,8,9,13,17]],0.)

def score(a):
    p=physical(a)
    v=p[:,:,0]
    return (.5*v.mean(1)+.5*np.median(v,axis=1)+
            2*p[:,:,1].mean(1)+.25*p[:,:,4].mean(1)+
            6*(1-a[:,:,10].mean(1)))

def violation(a,pre):
    assert np.isfinite(a).all() and not a[:,:,[11,18,20]].any()
    awake=a[:,:,1]+a[:,:,3]+a[:,:,2]
    rc=np.where(a[:,:,10]==0,a[:,:,4],0.)
    bad=np.maximum(0,rc-200)
    m=np.maximum(0,pre[:,:,:2])
    return (m.max((1,2))+.05*m.sum((1,2))+.03*np.log1p(pre[:,:,2:].sum((1,2)))+
            .05*np.log1p(awake.sum(1))+.1*np.log1p(bad.sum(1)/20)+
            5*a[:,:,21].sum(1))

def ranking(a,pre):
    loss=violation(a,pre)
    fit=.65*score(a)+.35*score(a[:,:2])
    return np.lexsort((-fit,loss)),loss,fit

def mixed():
    cfg=np.ones((16,3))
    cfg[:,0]=[10,2,10,130,10,8,10,40,10,32,10,130,10,128,10,40]
    return cfg

def tournament(front,mix,pre):
    loss=violation(np.concatenate((front,mix),axis=1),pre)
    fit=.7*score(front)+.3*score(mix)
    return np.lexsort((-fit,loss)),loss,fit
