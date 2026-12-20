import sys,os
from pathlib import Path
root=Path(__file__).resolve().parent
project=root.parents[2]
allow={root.parent/name for name in ('l1b_living_quadruped/raw/warm.pt','l1e_lowdim_synergy_stream/quad_env.py','e1c_warp_aligned/raw/evo_dna_warp_aligned.npz','e1c_warp_aligned/core.hpp','e1c_warp_aligned/weights.py','e1c_warp_aligned/native.cpp','e1c_warp_aligned/sim.py')}
allow.update(root.parent/"e1c_warp_aligned"/k for k in ("policy.py","validate.py","handref.py","build.sh"))
def guard(event,args):
 if event!='open' or not isinstance(args[0],(str,bytes)):return
 p=Path(os.path.abspath(os.fsdecode(args[0])))
 if p.is_relative_to(project) and not p.is_relative_to(project/'.venvs/gpu_physics') and not p.is_relative_to(root):
  if p not in allow or args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):raise PermissionError(p)
sys.addaudithook(guard)
