import os,sys
from pathlib import Path
def guard():
 root=Path.cwd().resolve()
 def check(event,args):
  if event=='import' and args[0] in ('synergy_stream','common'):raise PermissionError(args[0])
  if event!='open' or not isinstance(args[0],(str,bytes)):return
  path=Path(os.path.abspath(os.fsdecode(args[0])))
  if path.is_relative_to(root.parents[2]) and not path.is_relative_to(root):
   if path.is_relative_to(root.parents[2]/'.venvs/gpu_physics') and not args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):return
   if path in {root.parent/'l1e_lowdim_synergy_stream/quad_env.py',root.parent/'l1b_living_quadruped/raw/warm.pt'} and not args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):return
   raise PermissionError(str(path))
 sys.addaudithook(check)
