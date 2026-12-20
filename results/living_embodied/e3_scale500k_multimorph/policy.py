import numpy as np

GEN, POP = 164, 256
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

LIVES=POP*12
CHECKPOINTS=(17,66,114,163,164)
def score(a):
    p=physical(a)
    v=p[:,:,0]
    return (.4*v.mean(1)+.4*np.median(v,axis=1)+.2*np.quantile(v,.25,axis=1)+
            2*p[:,:,1].mean(1)+.25*p[:,:,4].mean(1))
def violation(a,pre,reversible):
    assert np.isfinite(a).all() and not a[:,:,[11,18,20]].any()
    awake=a[:,:,1]+a[:,:,3]+a[:,:,2]
    bad=np.where((a[:,:,10]==0)&reversible,np.maximum(0,a[:,:,4]-200),0.)
    m=np.maximum(0,pre[:,:,:2])
    return (m.max((1,2))+.05*m.sum((1,2))+.03*np.log1p(pre[:,:,2:].sum((1,2)))+
            .05*np.log1p(awake.sum(1))+.1*np.log1p(bad.sum(1)/20)+
            5*a[:,:,21].sum(1))
def rank(front,mix,crawler,qpre,cpre):
    loss=violation(np.concatenate([front,mix],1),qpre,True)+violation(crawler,cpre,False)
    fit=.65*score(front)+.15*score(mix)+.2*score(crawler)
    return np.lexsort((-fit,loss)),loss,fit
def schedule(g):
    r=np.random.default_rng(610000+g)
    a=np.ones((8,3));a[:,0]=[10]*4+[2,8,r.choice([32,128]),r.choice([130,40])]
    a[[3,6],1:]=r.uniform([.85,.80],[1.15,1.20],(2,2))
    b=np.ones((4,3));b[:,0]=[10,40,32,r.choice([2,8])]
    # Permute complete 16-seed blocks before splitting by morphology.
    def block(k):
        return np.random.default_rng(620000+k*1000+(g-1)//k).permutation(TRAIN).reshape(k,-1)[(g-1)%k].tolist()
    return block(2),a,block(4),b
def final_cfg():
    a=np.ones((16,3));a[:,0]=[10,2,10,130,10,8,10,40,10,32,10,130,10,128,10,40]
    a[::2,1:]=np.random.default_rng(632911).uniform([.85,.8],[1.15,1.2],(8,2))
    b=np.ones((16,3));b[:,0]=[10,2,40,32,10,8,40,32]*2
    return a,b
