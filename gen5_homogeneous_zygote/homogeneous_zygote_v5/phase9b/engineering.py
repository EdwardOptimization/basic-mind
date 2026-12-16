import subprocess as sp, ctypes as ct, numpy as np
from pathlib import Path
from pin import SRC,OUT,dump,sha
from pedigree import read,digest,SEL
from design import *
def scalar(tmp):
    p=tmp/'scalar.so'
    sp.run(['g++','-std=c++17','-O3','-march=native','-fopenmp','-shared','-fPIC','-DARENA_CELLS=16','scalar.cpp','-o',p],cwd=SRC,check=True)
    n=4096
    lib=ct.CDLL(str(p))
    g=np.random.Generator(np.random.PCG64(981309021)).integers(256,size=(n,80),dtype='uint8')
    a=np.empty((n//4,5),'i4');i=np.arange(n//4)
    a[:,0]=i+1810100000;a[:,1]=i%5;a[:,2]=i*197;a[:,3]=np.array([1,4,16,16,16,16])[i%6];a[:,4]=i%3!=0
    y=np.zeros((n,14),'i4');z=np.zeros((n,lib.pool_size()),'u1')
    ptr=lambda x:ct.c_void_p(x.ctypes.data)
    assert lib.pools(ptr(g),ptr(a),ptr(y),n,ptr(z))==0
    v=dict(sha256=digest(y),pool_sha256=digest(z),pool_bytes=z.size,count=n)
    assert all(read(SEL/'local/receipt.json')['tests'][1][k]==x for k,x in v.items())
    return v
def bridge(tmp):
    n=128
    dna=np.fromfile(OUT/'development/pilot.bin',np.uint8)
    plans=tasks(dna,1819300000,n,[3,4],tests=(0,),caps=(1,4,16))[0]
    old=evaluate(tmp/'trial0.so',plans)
    plans['test']=15
    tied=evaluate(tmp/'trial1.so',plans)
    skipped={'bytes_live','scalars_live','digest_lo','digest_hi'}
    for k in DT.names:
        if k not in skipped:assert np.array_equal(old[k],tied[k]),k
    return dict(lives=plans.size,fields=len(DT.names)-len(skipped),excluded=sorted(skipped),delta=0)
if __name__=='__main__':
    import sys
    d=Path(sys.argv[1])
    j=dict(cpu=scalar(d),tied=bridge(d));print(j)
    dump(OUT/'development/bridge.json',j,True)
