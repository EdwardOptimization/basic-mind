import os,sys,pathlib
ROOT=pathlib.Path(__file__).resolve().parent
assert pathlib.Path.cwd()==ROOT
EXT=ROOT.parent/'l1e_lowdim_synergy_stream'
WARM=ROOT.parent/'l1b_living_quadruped/raw/warm.pt'
SHA='d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d'
def install(ref=False):
    for k in ('HOME','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','CUDA_CACHE_PATH','TORCH_HOME'):
        os.environ[k]=str(ROOT/'.tmp')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
    sys.dont_write_bytecode=True
    allowed={WARM,EXT/'quad_env.py'}
    if ref:
        assert pathlib.Path(sys.argv[0]).name=='reference.py'
        allowed.update([EXT/n for n in ('common.py','synergy_stream.py','raw/healthy_basis.npz')])
    accesses=set()
    def hook(event,args):
        if event=='import' and not ref and args[0] in ('common','synergy_stream'): raise PermissionError(args[0])
        if event!='open' or isinstance(args[0],int):return
        p=pathlib.Path(os.path.realpath(args[0]))
        if p.is_relative_to(ROOT):return
        if p in allowed and not args[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC):
            accesses.add(str(p));return
        if p.is_relative_to(ROOT.parents[2]) or p.name in ('healthy_basis.npz','synergy_stream.py') or (args[2]&(os.O_CREAT|os.O_WRONLY|os.O_RDWR) and not str(p).startswith('/dev/')):
            raise PermissionError(p)
    sys.addaudithook(hook)
    return accesses
