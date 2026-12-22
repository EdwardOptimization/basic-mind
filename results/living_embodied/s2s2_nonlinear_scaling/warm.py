import runtime
import numpy as np
import gpu_engine as ge
from gpu_engine import wp
from streams import gpu_data


def batch(dna, L, g):
    assert L == 195 and dna.shape == (4, 2, 1024, 72) and 1 <= g <= 100
    wx, go = gpu_data(g)
    a,r,c=np.indices((4,2,1024)).reshape(3,-1)
    jobs=np.column_stack((np.zeros_like(a),r,a,np.full_like(a,L))).astype("i")
    return [(dna[a,r,c],jobs,wx,go)]*2


def construct(args):
    engines = []
    for body, arg in zip(("quad", "crawler"), args):
        e = ge.Engine(body, len(arg[0]))
        e.capture(arg)
        engines.append(e)
    return engines


def launch(eng, key, ticks):
    for _ in range(ticks):
        for e in eng:
            wp.capture_launch(e.graph[key], stream=e.stream)
    wp.synchronize()
if __name__=='__main__':
    from train import PGPE
    ge.init()
    args=batch(PGPE().draw(1),195,1)
    for e,arg in zip(construct(args),args):
        wx=arg[2].copy()
        for tilt in [0.,2.5,-2.5]:
            wx[:,0,63]=tilt
            e.reset(*arg[:2],wx,arg[3])
            e.control()
            expected=np.array([-1,-1,1,1,-1,-1,1,1] if e.n==8 else [-1,-1,1,1,0,0])
            gear=np.where(tilt*expected<0,.25,1.)
            for k in range(4):
                ge.mw.step(e.m,e.d)
                wp.synchronize()
                assert np.all(e.m.actuator_gear.numpy()[:,:,0]==gear)
                assert np.allclose(e.d.xfrc_applied.numpy()[:,:,1],tilt*e.mass.numpy())
                assert np.allclose(e.d.xfrc_applied.numpy()[:,:,[0,2,3,4,5]],0)
                assert np.allclose(e.brain.x.numpy()[3*e.n+1:3*e.n+4].T,[0,-tilt/np.hypot(9.81,tilt),9.81/np.hypot(9.81,tilt)])
        print('force check',e.body,flush=True)
