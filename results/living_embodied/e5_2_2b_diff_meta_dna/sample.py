import numpy as np, sys, ctypes as ct, csv, hashlib
from pathlib import Path
def layout(n):
    spec=[]
    for a in range(32):
        for k in (range(6) if n==8 else range(6,10)):
            mask=[0,0,10,160,2<<(2*(a%4)),0,0,0,[10,2,40,32,10,8,40,32][a%8],[2,40,32,10,8,40,32,10][a%8]][k]
            spec.append((1001+a,k,mask,int(k==(a*3)%10)))
    return np.array(spec,'i')
def arrays(n):
    d=n*3+14
    a=layout(n)
    return a,np.empty((len(a),800,2*d+128+3*n+3),'f'),np.empty((len(a),25,516+3*d+n+3),'f')
if __name__=='__main__':
    g=np.load('../e3_scale500k_multimorph/raw/evo_dna_500k.npz')['dna']
    with open(sys.argv[1],'w') as f:
        wr=csv.writer(f).writerow
        wr('motors seed domain mask heldout sum_v caps upright torque amp rho min_up checks sha256'.split())
        for n in [8,6]:
            lib=ct.CDLL(f'./sample{n}.so')
            assert lib.init()==0
            a,x,s=arrays(n)
            met=np.zeros((len(a),8))
            lib.collect.argtypes=[ct.c_int]+[ct.c_void_p]*5
            assert lib.collect(len(a),*(p.ctypes.data for p in [a,g,x,s,met]))==28
            assert np.isfinite(x).all() and np.isfinite(s).all()
            for spec,r,t,m in zip(a,x,s,met):
                h=hashlib.sha256(r);h.update(t)
                wr([n,*spec,*m,h.hexdigest()])
            f.flush()
            for arr in (x,s):sys.stdout.buffer.write(memoryview(arr))
