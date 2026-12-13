"""D118. Packed wire format. Only the single frozen two-action protocol is callable."""
from pathlib import Path
from functools import lru_cache
from numpy.testing import assert_array_equal as eq
import numpy as np
import hashlib,json,ctypes as ct,subprocess,time,sys
SRC=Path(__file__).resolve().parent
GENES=200;WIDTH=204;WORDS=9;BINS=96;EVENT=36
NAMES=('net injury hit safe active seek requests refused grown replaced folds freed credited edits feedback '
       'delay width scans peak_bytes peak_nodes used bytes young left right net_after injury_after seek_after '
       'act_after hits_after wait net_back hit_back nonzero_parent precision withheld grown_extra sum_bytes '
       'sum_nodes fresh_action revisits matches max_visits hash_heap hash_upstream').split()+[f's{i}' for i in range(8)]+[f'motor{i}' for i in range(6)]+['invalid','tail','events','signal','cost']
NAMES+=('fixed_parent fixed_pairs motor_scores hidden heads relocation edge_scan '
        'qualified paused first sleep wake_ok wake_failed paid refuted invalid_write '
        'shield compact parallel retire_win retire_sleep blocked exhausted linked probe check '
        'state_digest success_trace shock_trace asleep paired strikes').split()
assert len(NAMES)==BINS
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
def compile_one(root,kind='device',family='local'):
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
def simulate(path,g,w,t,trace=False,actions=2):
    assert g.ndim==2 and g.dtype==np.int8 and g.shape[1]==WIDTH and g.flags.c_contiguous
    assert w.ndim==2 and w.dtype==np.uint32 and w.shape[1]==WORDS and w.flags.c_contiguous
    assert actions==2 and t in (1024,2560) and 0<len(g)*len(w)<2**22
    assert np.all((w[:,1]==116)|(w[:,1]==118)) and np.all((w[:,2]>=2)&(w[:,2]<=4))
    assert (w[:,5]<=8).all() and (w[:,6]<=128).all() and (w[:,7]<=32).all()
    shape=(len(g),len(w))
    vals=np.empty((*shape,BINS),np.int32)
    detail=np.empty((*shape,t*actions,EVENT),np.uint32) if trace else None
    clock=ct.c_float()
    fn=bind(path);tic=time.perf_counter()
    err=fn(g.ctypes.data,w.ctypes.data,len(w),len(g),t,vals.ctypes.data,detail.ctypes.data if trace else None,ct.byref(clock))
    timing=np.array([time.perf_counter()-tic,clock.value/1000])
    if err:raise RuntimeError(err)
    if vals[...,[59,79]].any():raise ValueError('illegal physical record')
    assert (vals[...,4]==t*actions).all()
    return vals,detail,timing

def turn(seed,source):
    k=(int(seed)+0x6c8e9cf5*source)%2**32
    for bits,prime in ((16,0x7feb352d),(15,0x846ca68b)):
        k=((k^(k>>bits))*prime)%2**32
    return (k^(k>>16))%128
def compact(trace):
    a=trace[:,:,0::2,:];b=trace[:,:,1::2,:]
    y=b[...,13]&255
    code=np.where(y==4,0,np.where(y==2,1,np.where(y==24,2,3))).astype(np.uint16)
    if not ((y==4)|(y==2)|(y==24)|(y==208)).all():raise ValueError('payoff code')
    out=(code<<6)|((b[...,13]>>24).astype(np.uint16)<<14)
    for i,v in enumerate((a,b)):
        x=v[...,5]
        out|=((x&255).astype(np.uint16)<<(3*i))
        out|=(((v[...,6]>>26)&1).astype(np.uint16)<<(8+i))
        out|=(((x>>16)&1).astype(np.uint16)<<(10+i))
        out|=(((x>>24)&1).astype(np.uint16)<<(12+i))
    return out
def identical(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype or not np.array_equal(a,b):raise ValueError('record mismatch')
