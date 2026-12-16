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
    g=np.random.Generator(np.random.PCG64(965106704)).integers(256,size=(n,80),dtype='uint8')
    a=np.empty((n//4,5),'i4');i=np.arange(n//4)
    a[:,0]=i+2010100000;a[:,1]=i%5;a[:,2]=i*197;a[:,3]=np.array([1,4,16,16,16,16])[i%6];a[:,4]=i%3!=0
    y=np.zeros((n,14),'i4');z=np.zeros((n,lib.pool_size()),'u1')
    ptr=lambda x:ct.c_void_p(x.ctypes.data)
    assert lib.pools(ptr(g),ptr(a),ptr(y),n,ptr(z))==0
    v=dict(sha256=digest(y),pool_sha256=digest(z),pool_bytes=z.size,count=n)
    assert all(read(SEL/'local/receipt.json')['tests'][1][k]==x for k,x in v.items())
    return v
def bridge(tmp):
    path=tmp/'witness.so'
    sp.run(['g++','-std=c++17','-O3','-march=native','-fopenmp','-shared','-fPIC','-DARENA_CELLS=16','openwater.cpp','-o',path],cwd=SRC,check=True)
    lib=ct.CDLL(str(path))
    genome=np.fromfile(OUT/'DNA_E9_C9.bin',np.uint8)
    raw=np.zeros((4,1024,14),'i4')
    assert lib.witness(ct.c_void_p(genome.ctypes.data),1024,ct.c_void_p(raw.ctypes.data))==0
    assert not raw[1:3,:,5:11].any()
    assert (raw[:,:,12]<=16).all()
    out=dict(n=1024,windows=16,ticks=96,chem_error=0,raw=digest(raw),samples={})
    for key,z in zip(['intact','fixed','no_assoc','isolate'],raw):
        sample={}
        for name,m in [('all',z[:,0]>0),('reflected',z[:,2]>0),('large',6*z[:,1]>=65536)]:
            q=z[m]
            sample[name]=dict(n=len(q),alignment=(q[:,5:11].mean(0)/(2048*16)).tolist(),align60=q[:,13].mean()/2048,
                     positive60=int((q[:,13]>0).sum()),mean_thrust=q[:,11].mean()/96,terminal_N=float(q[:,12].mean()))
        out['samples'][key]=sample
    return out
if __name__=='__main__':
    import sys
    d=Path(sys.argv[1])
    j=dict(cpu=scalar(d),openwater=bridge(d))
    dump(OUT/'development/bridge.json',j,True)
    print(j['cpu'],j['openwater']['samples']['intact'])
