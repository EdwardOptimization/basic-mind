"""Check the full fixed-width receipt schema on the host. No policy access."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import numpy as np
@lru_cache(None)
def auditor(folder):
    target=Path(folder).resolve()/'inspector.so'
    assert not target.exists()
    subprocess.run(['g++','-O3','-std=c++17','-Wall','-Wextra','-Werror','-fopenmp','-fPIC',
                    '-shared',str(Path(__file__).with_suffix('.cc')),'-o',str(target)],check=True)
    entry=ct.CDLL(str(target)).validate
    p=ct.c_void_p;entry.argtypes=[p,ct.c_int,ct.c_int,p,p];entry.restype=ct.c_int
    return entry
def audit(folder,events,stats):
    assert stats.shape[:-1]==events.shape[:-2] and stats.shape[-1]==36 and events.shape[-1]==30
    assert stats.dtype==np.int32 and events.dtype==np.uint32
    assert events.flags.c_contiguous and stats.flags.c_contiguous
    narrow=np.empty((*events.shape[:-1],4),np.uint32)
    rc=auditor(folder)(events.ctypes.data,stats.size//36,events.shape[-2],stats.ctypes.data,narrow.ctypes.data)
    if rc:raise ValueError('ledger check',rc)
    return narrow

