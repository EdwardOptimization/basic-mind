"""Exact local replay for normal intact v2 policies only. No estimates of downstream policy value."""
import ctypes as ct,subprocess
from pathlib import Path
import numpy as np
from functools import lru_cache
@lru_cache(None)
def _load(tmp,source):
    lib=Path(tmp)/'shadow.so'
    assert not lib.exists()
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-fopenmp','-Wall','-Wextra','-Werror',
                    '-I'+str(source),str(Path(__file__).with_suffix('.cc')),'-o',str(lib)],check=True)
    ptr=ct.c_void_p
    f=ct.CDLL(str(lib)).shadow_decision
    f.argtypes=[ptr,ptr,ct.c_int,ct.c_int,ptr];f.restype=ct.c_int
    return f
def replay(tmp,source,tape,g):
    assert g.dtype==np.int8 and tape.dtype==np.uint32
    assert g.shape==(*tape.shape[:-2],304) and tape.shape[-1]==30
    tape=np.ascontiguousarray(tape);g=np.ascontiguousarray(g)
    flags=np.zeros(tape.shape[:-1],np.uint8)
    assert _load(tmp,source)(tape.ctypes.data,g.ctypes.data,g.size//304,tape.shape[-2],flags.ctypes.data)==0
    assert np.array_equal(flags&3,tape[...,12]>>24)
    return flags
def decompose(flags):
    out={}
    for name,bit in [('erase_next',8),('erase_danger',16),('erase_meal',32)]:
        effect=flags&bit!=0
        out[name+'_changes']=int(effect.sum())
        out[name+'_drops_veto']=int((effect&(flags&2!=0)).sum())
        out[name+'_adds_veto']=int((effect&(flags&2==0)).sum())
    return out

