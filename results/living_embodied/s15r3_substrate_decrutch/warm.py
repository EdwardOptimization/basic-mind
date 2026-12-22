import runtime
import numpy as np, warp as wp
import gpu_engine as ge
from streams import gpu_data

def batch(dna,L,g):
    assert L==180 and dna.shape==(4,2,256,60)
    wx,go=gpu_data(g)
    jobs=np.array([(f,r*2+s,a,L) for f,a,r,c,s in np.ndindex(4,4,2,256,2)],'i')
    genes=np.tile(dna.reshape(-1,60).repeat(2,axis=0),(4,1))
    return [(genes[i:j],jobs[i:j],wx,go) for i,j in [(0,12288),(12288,16384)]]

def construct(args):
    engines=[]
    for body,a in zip(['quad','crawler'],args):
        e=ge.Engine(body,len(a[0]))
        e.capture(a)
        engines.append(e)
    return engines

def launch(eng,key,ticks):
    for i in range(ticks):
        for e in eng:
            wp.capture_launch(e.graph[key],stream=e.stream)
    wp.synchronize()
