"""Auxiliary diagnostics. No optimizer and no updates to any genome."""
from lives import *
from rig import TRAIN
def clearance(q):
    # Analytic lower endpoint of each world-space capsule, minus radius.
    return np.min(q.d.geom_xpos[2:,2]-q.m.geom_size[2:,1]*abs(q.d.geom_xmat[2:,8])-q.m.geom_size[2:,0])
def stress(arg):
    seed,gain,tau=arg
    from quad_env import Quad
    assert seed in TRAIN
    q=Quad(seed);q.reset();invert(q)
    min_gap=1.;peak=-1.;touch=0;peak_force=0.;peak_z=0.
    def measure(d,j):
        nonlocal min_gap,peak,touch,peak_force,peak_z
        min_gap=min(min_gap,clearance(q));peak=max(peak,d.xmat[1,8])
        peak_z=max(peak_z,d.xpos[1,2]);peak_force=max(peak_force,max(abs(d.qfrc_actuator[6:])))
        touch+=int(any(a==0 and b>=2 for a,b in d.contact.geom))
    q.hook=measure
    r=np.random.default_rng(seed+890);x=np.zeros(8)
    a=np.exp(-1/tau);b=np.sqrt(1-a*a)
    for _ in range(1500):
        x=a*x+b*r.normal(size=8)
        q.step(np.tanh(gain*x))
    return dict(seed=seed,gain=gain,tau=tau,peak_up=peak,peak_z=peak_z,peak_force=peak_force,min_gap=min_gap,touch=touch)
def upright(arg):
    mode,arm,seed=arg
    q=create(seed);brain=Motor(genome(mode,arm),mode,seed,arm!=ARMS[1])
    o=q.obs();v=0.;speed=[];up=[];cap=0
    def hook(d,j):
        assert d.qfrc_actuator[7]==d.qfrc_actuator[9]==0
    for i in range(27000):
        if i==S1:
            q.hook=hook
            start=float(o[24])
        old=float(o[24])
        o,s,c=q.step(brain.act(o,v),BAD if i>=S1 else (),audit=i>=S1)
        v=dopamine(mode,old,float(o[24]),s)
        if i>=S1:
            speed.append(1000*s);up.append(o[24]>.7);cap+=c
    return dict(mode=mode,arm=arm,seed=seed,start_up=start,early=np.mean(speed[:1500]),late=np.mean(speed[-3000:]),late_upright=np.mean(up[-3000:]),caps=cap)
if __name__=='__main__':
    with mp.Pool(10) as p:
        write('gap',p.map(stress,[(s,a,t) for a in (.5,1.5,8) for t in (.2,2,5,15,40) for s in TRAIN[:8]]))
        # Only the stable variant, separate from the life with forced inversion.
        write('upright_injury',p.map(upright,arguments([1]),chunksize=1))
