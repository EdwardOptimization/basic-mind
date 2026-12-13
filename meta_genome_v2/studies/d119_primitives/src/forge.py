"""D119 known-family ABI. No structures from the isolated final evaluation."""
import os,sys,hashlib,json,time,ctypes as ct,subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
from numpy.testing import assert_array_equal as eq
HERE=Path(__file__).resolve().parent
K=304;WIDTH=8;COLS=36;WORDS=30;START=32768
LABELS=('energy surplus ticks moves base upkeep think motion food injury hits attacks '
        'plans veto sleeps wakes evict birth updates zero transfer active load receipts '
        'peak_bytes peak_active death alive path_hash parallel forecasts correct folds credits heavy invalid').split()
assert len(LABELS)==COLS and __debug__ and sys.byteorder=='little'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(2**21),b''):h.update(x)
    return h.hexdigest()
def digest(x):return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()
def fingerprint(x):return np.frombuffer(bytes.fromhex(digest(x)),np.uint8)
def save(p,d):
    with Path(p).open('x') as f:json.dump(d,f,ensure_ascii=False,allow_nan=False,indent=1)
def read(p):return json.loads(Path(p).read_text())
def packet(p,**data):
    with Path(p).open('xb') as f:np.savez_compressed(f,**data)
def hardware():
    z=subprocess.check_output(['nvidia-smi','--query-gpu=name,compute_cap','--format=csv,noheader'],text=True)
    model,arch=z.strip().splitlines()[0].split(', ')
    return model,arch.replace('.','')
def compile_lib(tmp,kind,stem='forage'):
    assert kind in ('gpu','cpu','independent')
    tmp=Path(tmp).resolve()
    path=tmp/(kind+'.so')
    assert not path.exists()
    if kind=='gpu':
        source=HERE/(stem+'.cu')
        cmd=['nvcc','-arch=sm_'+hardware()[1],'-Xcompiler=-fPIC','-Xptxas=-v']
    else:
        source=HERE/(stem+('_ref' if kind=='independent' else '')+'.cc')
        cmd=['g++','-Wall','-Wextra','-Werror','-Wno-unknown-pragmas','-fPIC','-fopenmp']
    subprocess.run([*cmd,'-O3','-std=c++17','-shared',str(source),'-o',str(path)],check=True)
    return path
@lru_cache(None)
def bind(path):
    f=ct.CDLL(str(Path(path).resolve())).pasture
    f.argtypes=[ct.c_void_p,ct.c_void_p]+[ct.c_int]*6+[ct.c_void_p,ct.c_void_p]
    f.restype=ct.c_int
    return f
def pasture(lib,genes,worlds,length,events=False,cut=0,branch=0):
    assert genes.ndim==3 and genes.shape[2]==K and genes.dtype==np.int8
    assert worlds.ndim==3 and worlds.shape[2]==WIDTH and worlds.dtype==np.uint32
    assert genes.flags.c_contiguous and worlds.flags.c_contiguous
    m,p,_=genes.shape
    n=worlds.shape[1];sz=m*p*n
    assert m==len(worlds) and 0<sz<2**24 and 1<=length<=8192 and 0<=cut<=6
    assert (worlds[:,:,1]<6).all() and (worlds[:,:,2]>=1).all() and (worlds[:,:,2]<=16).all()
    assert (worlds[:,:,4]<=4).all() and (worlds[:,:,5]<=2).all() and (worlds[:,:,7]<80).all()
    a=np.empty((m,p,n,COLS),np.int32)
    b=np.zeros((m,p,n,length,WORDS),np.uint32) if events else None
    fn=bind(lib)
    tic=time.perf_counter()
    err=fn(genes.ctypes.data,worlds.ctypes.data,m,p,n,length,cut,branch,a.ctypes.data,
           b.ctypes.data if events else None)
    dur=time.perf_counter()-tic
    if err:raise RuntimeError(f'pasture error {err}')
    if a[...,35].any():raise ValueError('invariant')
    return a,b,dur
def training(start,n,entropy):
    assert 30_000_000<=start and start+n<=90_000_000 and n%24==0
    w=np.zeros((n,WIDTH),np.uint32)
    w[:,0]=(np.arange(start,start+n,dtype=np.uint64)*2654435761+0x640db9d7).astype('u4')
    r=np.random.default_rng(entropy)
    k=np.tile(np.arange(6),n//6);w[:,1]=k
    w[:,2]=np.minimum(16,np.array([1,2,2,3,4,6])[k]+(r.integers(0,2**16,n)%np.array([1,4,6,6,6,7])[k]))
    w[:,3]=np.where(k==0,0,r.choice([0,4,5],n))
    w[:,4]=np.where(k==0,0,r.integers(0,3,n))
    w[:,6]=r.integers(2**32,size=n,dtype=np.uint32)
    w[:,7]=r.integers(0,32,n)
    return w
def control(rand,shape,amp=8):
    return rand.integers(-amp,amp+1,size=(*shape,K),dtype=np.int8)
def sizes(lib):
    arr=np.zeros(7,np.int32)
    assert ct.CDLL(str(Path(lib).resolve())).sizes(ct.c_void_p(arr.ctypes.data))==0
    return arr.tolist()
def balance(a):
    v=np.moveaxis(a.astype(np.int64),-1,0)
    eq(v[0],START+v[8]-v[9]-v[4]-v[5]-v[6]-v[7])
    eq(v[1],np.maximum(0,v[0]-START))
    eq(v[2]*40,v[4]);eq(v[12]*6,v[6]);eq(v[27],v[0]>0);eq(v[26]>0,v[0]<=0)
    assert (v[13]<=v[12]).all() and (v[3]<=v[2]).all()
    assert ((v[26]==0)|(v[1]==0)).all() and not v[35].any()
    assert (v[24]<=464).all() and (v[25]<=16).all()

