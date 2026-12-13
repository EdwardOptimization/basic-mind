"""Meta-Genome v1. Single-contact development ABI only."""
from pathlib import Path
from functools import lru_cache
from numpy.testing import assert_array_equal as eq
import numpy as np
import hashlib,json,ctypes as ct,subprocess,time,sys
SRC=Path(__file__).resolve().parent
GENES=200;WIDTH=204;WORDS=9;BINS=64;EVENT=16
(MUTE,ALLBITS,NOELIG,NOFOLD,LIMIT12,EARLY,KEEP,NOSEEK,NOBRAKE,SINGLE,TWOHIT,FROZEN,
 NOISE_PROBE,NOSIGNAL,FIXORDER,FIXGROW,NOMIX,NOWRITE,NOHIDDEN,_UNUSED,NOPLASTIC)=(1<<i for i in range(21))
FAMILIES=('stable','shift','drift','gaps','damage','roam')
NAMES=('net injury hit safe active seek requests refused grown replaced folds freed credited edits feedback '
       'delay width scans peak_bytes peak_nodes used bytes young left right net_after injury_after seek_after '
       'act_after hits_after wait net_back hit_back nonzero_parent precision withheld grown_extra sum_bytes '
       'sum_nodes fresh_action revisits matches max_visits hash_heap hash_upstream').split()+[f's{i}' for i in range(8)]+[f'motor{i}' for i in range(6)]+['invalid','tail','events','signal','cost']
assert len(NAMES)==BINS and NAMES[43]=='hash_heap'
def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()
def checksum(a):return np.frombuffer(bytes.fromhex(digest(a)),np.uint8)
def save(root,file,obj):
    with (root/file).open('x') as f:json.dump(obj,f,indent=1,ensure_ascii=False,allow_nan=False)
def npz(root,name,**values):
    with (root/name).open('xb') as f:np.savez_compressed(f,**values)
def hw():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=name,compute_cap','--format=csv,noheader']).decode()
    name,version=s.strip().splitlines()[0].split(', ')
    return name,version.replace('.','')
def compile_one(root,kind='device',family='mg1'):
    assert kind in ('device','cpp','independent')
    target=root/(kind+'.so')
    assert not target.exists()
    if kind=='device':
        cmd=['nvcc','-arch=sm_'+hw()[1],'-Xcompiler=-fPIC','-Xptxas=-v',str(SRC/(family+'_gpu.cu'))]
    else:
        cmd=['g++','-Wall','-Wextra','-fopenmp','-fPIC',str(SRC/(family+('_host.cc' if kind=='cpp' else '_witness.cc')))]
    subprocess.run([*cmd,'-std=c++17','-shared','-O3','-o',str(target)],check=True)
    return target
@lru_cache(None)
def bind(path):
    fun=ct.CDLL(str(path.resolve())).measure
    fun.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    fun.restype=ct.c_int
    return fun
def simulate(path,g,w,t,trace=False,actions=1):
    assert g.ndim==2 and g.dtype==np.int8 and g.shape[1]==WIDTH and g.flags.c_contiguous
    assert w.ndim==2 and w.dtype==np.uint32 and w.shape[1]==WORDS and w.flags.c_contiguous
    assert actions in (1,2) and 0<t<=16000 and 0<len(g)*len(w)<2**22
    if actions==1:
        assert (w[:,1]<6).all() and (w[:,2:4]>=1).all() and (w[:,2:4]<=8).all()
    assert (w[:,5]<=8).all() and (w[:,6]<=128).all() and (w[:,7]<=32).all()
    shape=(len(g),len(w))
    vals=np.empty((*shape,BINS),np.int32)
    detail=np.empty((*shape,t*actions,EVENT),np.uint32) if trace else None
    clock=ct.c_float()
    fn=bind(path);tic=time.perf_counter()
    err=fn(g.ctypes.data,w.ctypes.data,len(w),len(g),t,vals.ctypes.data,detail.ctypes.data if trace else None,ct.byref(clock))
    timing=np.array([time.perf_counter()-tic,clock.value/1000])
    if err:raise RuntimeError(err)
    if vals[...,59].any():raise ValueError('illegal physical record')
    assert (vals[...,4]==t*actions).all()
    return vals,detail,timing
def mode(g,flags):
    h=np.ascontiguousarray(g.copy())
    h[...,200:].view(np.uint32)[...,0]|=np.uint32(flags)
    return h
def pulse(bonus=12,penalty=24,mix_a=1,mix_b=1,up=8,down=8,flags=0):
    g=np.zeros(WIDTH,np.int8)
    g[64:184].reshape(6,20)[:,0]=[bonus,penalty,2*mix_a,2*mix_b,2*(up-8),2*(down-8)]
    g[184]=8;g[194]=8
    return mode(g,flags)
def initial(seed,n):
    r=np.random.default_rng([11312,seed])
    g=np.zeros((n,WIDTH),np.int8)
    x=r.integers(-6,7,(n,GENES),dtype=np.int8)
    x*=r.integers(0,3,x.shape,dtype=np.int8)<1
    g[:,:GENES]=x
    return g
def packet(seed,first,n,only=False):
    assert 0<=first<first+n<=2**32 and n%6==0
    r=np.random.default_rng([1131211,seed,first,n])
    w=np.empty((n,WORDS),np.uint32)
    w[:,0]=np.arange(first,first+n,dtype=np.uint64)*2654435761+0x640db9d7
    w[:,1]=r.permutation(np.arange(n)%6)
    if only:w[:,1]=0
    for j,options in enumerate(((2,3,4,5),(2,3,4),(0,4,5),(0,1,2),(0,1,3),(0,1)),2):w[:,j]=r.choice(options,n)
    p=w[:,1]==3
    w[p,6]=r.choice([4,8,16,32],p.sum());w[p,7]=r.choice([0,4,8,12],p.sum())
    p=w[:,1]==4
    w[p,5]=r.choice([3,4,5],p.sum());w[p,4]=r.choice([0,4,5],p.sum())
    p=w[:,1]==5
    w[p,6]=r.choice([1,7,15],p.sum());w[p,5]=r.choice([1,2,3],p.sum())
    w[:,8]=np.random.default_rng([1819,seed,first,n]).integers(2**32,size=n,dtype=np.uint32)
    return w
def quick(root):
    a=root/'device.so';b=root/'cpp.so'
    if not a.exists():compile_one(root)
    if not b.exists():compile_one(root,'cpp')
    g=initial(199,192)
    g[:4]=[pulse(),pulse(0),pulse(24,0),pulse(8,32,0,0,14,6)]
    w=packet(88,20000,192)
    for t in (8,127,256):
        aa,ab,x=simulate(a,g[:20],w[:54],t,True)
        ba,bb,y=simulate(b,g[:20],w[:54],t,True)
        eq(ab,bb);eq(aa,ba)
        print('parity',t,x,y,'M events/s CPU',t*20*54/1e6/y[0])
    for t in (192,256,256):
        z,_,x=simulate(a,g,w,t)
        print('speed',t,x,len(g)*len(w)*t/1e6/x)
    print(z[:4,:,:24].mean(1).round(2))
if __name__=='__main__':quick(Path(sys.argv[1]).resolve())
