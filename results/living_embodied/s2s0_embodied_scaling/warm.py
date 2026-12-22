import runtime
import numpy as np
import gpu_engine as ge
from gpu_engine import wp
from streams import gpu_data


def batch(dna, L, g):
    assert L == 180 and dna.shape == (4, 2, 1024, 72) and 1 <= g <= 75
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
    args=batch(PGPE().draw(1),180,1)
    for e,arg in zip(construct(args),args):
        e.reset(*arg)
        e.tick(True)
        wp.synchronize()
        assert np.allclose(e.d.xfrc_applied.numpy()[:,1,:3],arg[2][arg[1][:,1],0,62:]*e.mass)
        print('force check',e.body,e.mass,flush=True)
