import sys,os
from pathlib import Path
def protect():
    here=Path.cwd().resolve()
    root=here.parents[2]
    assert here.name=='e3_scale500k_multimorph'
    allowed={here.parent/'l1e_lowdim_synergy_stream/quad_env.py',here.parent/'l1b_living_quadruped/raw/warm.pt'}
    def hook(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.path.abspath(os.fsdecode(args[0])))
        write=args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if path.is_relative_to(here):return
        if write and not str(path).startswith('/dev/'):raise PermissionError(path)
        if path.is_relative_to(root) and not path.is_relative_to(root/'.venvs/gpu_physics') and path not in allowed:raise PermissionError(path)
    sys.addaudithook(hook)
