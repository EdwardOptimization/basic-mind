import runtime,ctypes as ct,json
from gates import genes,ptr,train_go
import numpy as np
def recruit(lib):
    # independent probes, no blind states or anatomy
    r=np.random.default_rng(320007)
    z=r.normal(size=(32,6))
    z=z/np.linalg.norm(z,axis=1)[:,None]*[.025,.025,.009,.55,.55,.55]
    g=genes()
    g[2:,70]=-3
    saved=dict(z=z,dna=g)
    counts={}
    for n in [16,20]:
        x=np.zeros((8000,116))
        v=np.load('raw/native%d.npz'%n)['log'][0,::4][:8000]
        x[:,3*n:3*n+9]=v[:,:9]
        x[:,86:86+n]=r.normal(size=(8000,n))
        x[:,110:]=np.repeat(z,250,axis=0)
        saved[f'x{n}']=x
        for a in (2,3):
            out=np.zeros((8000,38))
            lib.trace(a,n,8000,64,ptr(g[a]),ptr(x),ptr(out),0)
            assert np.isfinite(out).all()
            key='CD'[a-2]+str(n)
            counts[key]=int(out[-1,37])
            saved[key]=out
    return counts,saved
if __name__=='__main__':
    counts,saved=recruit(ct.CDLL(str(runtime.ROOT/'tmp/gates.so')))
    print(counts)
    np.savez_compressed('raw/recruit.npz',**saved)
    open('results/recruit.json','w').write(json.dumps(counts))
