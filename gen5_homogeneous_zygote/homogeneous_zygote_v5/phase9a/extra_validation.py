"""Additional undefined-behaviour audit, on a fixed development-only replay slice."""
from pathlib import Path
import tempfile, subprocess, sys, hashlib
from pin import SRC, OUT, dump
from fixtures import DEV_BASE, DEV, get
from design import evaluate,load,bins
import numpy as np

def audit(lib):
    dna=np.fromfile(DEV/'candidate.bin','u1')
    plan=bins([dna,dna,dna],DEV_BASE)
    y=load((DEV/'preview.i64').read_bytes(),plan)
    specs=[];reports=[]
    for k,sel in [('B',np.s_[2:,:,0:16]),('solo',np.s_[:,0:8]),('pvp',np.s_[:,0:8]),('orbit',np.s_[:,0:16])]:
        specs.append(plan[k][sel].ravel());reports.append(y[k][sel].ravel())
    raw=evaluate(lib,np.concatenate(specs),threads=12)
    assert np.concatenate(reports).tobytes()==raw.tobytes()
    return dict(items=len(raw),seed=DEV_BASE,bytes=raw.nbytes,digest=hashlib.sha256(raw).hexdigest(),delta=0)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'audit.so'
        subprocess.run(['g++','-std=c++17','-O2','-fsanitize=undefined','-fno-sanitize-recover=all','-fPIC',
                        '-fopenmp','-shared','trial.cpp','-o',lib],cwd=SRC,check=True)
        out=audit(lib)
        if '--readonly' in sys.argv:assert out==get(OUT/'sanitized_slice.json')
        else:dump(OUT/'sanitized_slice.json',out,True)
        print(out)
