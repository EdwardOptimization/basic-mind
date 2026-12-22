"""Closed source inventory, frozen payload and stage checks. Run from this directory."""
import runtime
from pathlib import Path
import hashlib, json, re, subprocess, sys
from datetime import datetime,timezone
import numpy as np

root=runtime.ROOT
parent=root.parent/'s15r9_basal_atp_sparse_td'
venv=root.parents[2]/'.venvs/gpu_physics/bin/python'
digests=dict(A='157e757b984f273923ee1d2336142a8201439eb4829e1fa603c47e8e2e692fbc',
 B='e1cf5b38ad79482f8b156274e804c87ff365920cd4399c826f51926f788e4db4',
 C='00e17871f67ffea7f033bcdb73e5125edf2e413e9170c4e34debf0b78105f957')
def utc():
    return datetime.now(timezone.utc).isoformat()
def dump(file,data):
    Path(file).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def hashfile(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def seal(name,paths):
    paths=list(map(str,paths))
    assert len(set(paths))==len(paths)>0
    lines=[hashfile(p)+'  '+p+'\n' for p in paths]
    with open(name+'.sha256','x') as f:f.writelines(lines)
    check(name)
def check(*names):
    for name in names:
        subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
def genes(write=False):
    lock=(parent/'LOCK.md').read_text()
    assert lock==Path('original/LOCK.md').read_text()
    dna=[]
    for a,h in digests.items():
        f=Path(f'raw/arm{a}.npz')
        assert hashfile(f)==hashfile(parent/f)
        with np.load(f,allow_pickle=False) as z:
            g=z['dna']
            assert re.search(rf'^- {a} {int(z["index"])} [\d.]+ `{h}`$',lock,re.M)
            assert g.shape==(72,) and g.dtype.str=='<f4' and np.isfinite(g).all()
            assert hashlib.sha256(g.tobytes()).hexdigest()==h
            raw=f.with_suffix('.f32')
            if write:
                with raw.open('xb') as w:w.write(g.tobytes())
            assert hashfile(raw)==h
            dna.append(g)
    return np.stack(dna)
