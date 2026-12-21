import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
assert __debug__
sys.dont_write_bytecode=True
Path('tmp').mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(Path('tmp').resolve()),MPLCONFIGDIR=str(Path('tmp/mpl').resolve()),XDG_CACHE_HOME=str(Path('tmp').resolve()),OMP_NUM_THREADS='32',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import ctypes as ct, numpy as np, subprocess as sp, time, csv, json,hashlib
R=Path('results')
A=['Rho-Only','Vol-Only','Dual-Rho-Vol','Dual-NoPlastic']
F=['Quad10','Quad160','QuadGain','Crawler40','Hex170']
files=['raw/arm1_rho.npz','raw/arm2_vol.npz','raw/arm3_dual.npz']
def check(name):
    sp.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
def sign(name,paths):
    with open(name+'.sha256','xb') as out:
        sp.run(['sha256sum',*paths],stdout=out,check=True)
def ptr(x):
    assert x.flags.c_contiguous
    return ct.c_void_p(x.ctypes.data)
def library(name,tag):
    sp.run(['bash','build.sh',name,tag],check=True)
    return ct.CDLL('./tmp/'+tag+'.so')
def noise(n,s):
    rng=np.random.default_rng(20000+s)
    d=3*n+14
    x=np.empty((16500,d+3))
    x[:,:d]=rng.normal(size=(16500,d))*.0005
    x[:,d:]=rng.normal(size=(16500,3))*.2
    x[1500:3000]*=10
    return x,np.random.default_rng(40000+s).normal(size=(16500,n))
def save(path,d):
    Path(path).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
