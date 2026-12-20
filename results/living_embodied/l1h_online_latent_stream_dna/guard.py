import sys, os, pathlib, json, hashlib
P=pathlib.Path
ROOT=P(__file__).resolve().parent
assert P.cwd()==ROOT
TMP=ROOT/'tmp'
for k in ('HOME','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','CUDA_CACHE_PATH','TORCH_HOME'):
 os.environ[k]=str(TMP)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
 os.environ[k]='1'
sys.dont_write_bytecode=True
ENV=ROOT.parent/'l1e_lowdim_synergy_stream'/'quad_env.py'
WARM=ROOT.parent/'l1b_living_quadruped'/'raw'/'warm.pt'
files=set()
def audit(event,args):
 if event=='import' and args[0] in ('common','synergy_stream'): raise RuntimeError(args[0])
 if event!='open' or not isinstance(args[0],(str,bytes)):return
 name=os.fsdecode(args[0])
 if 'healthy_basis' in name or 'synergy_stream.py' in name: raise PermissionError(name)
 if name.startswith(('/usr/','/lib/','/proc/','/sys/','/dev/','/home/quyaonan/miniforge3/')):return
 path=P(name).resolve()
 if path.is_relative_to(ROOT):return
 if path.is_relative_to(ROOT.parents[2]) or path in (ENV,WARM):
  if path not in (ENV,WARM) or args[2]&3: raise PermissionError(name)
  files.add(str(path))
sys.addaudithook(audit)
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
assert sha(WARM)=='d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d'
assert sha(ENV)=='ea45d91422cefb2437b71c59b9cf798cb4af82e05b5148f98ff9ae8f7321d13a'
