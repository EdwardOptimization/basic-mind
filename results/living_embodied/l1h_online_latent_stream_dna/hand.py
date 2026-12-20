"""Historical reference only. Never imported by engine, training or verification."""
from pathlib import Path
from time import perf_counter_ns
from seal import require_lock
require_lock()
import os,sys,importlib.util,csv,json,hashlib
D=Path.cwd()
assert __name__=='__main__' and (D/'raw/selection.json').exists()
src=(D.parent/'l1e_lowdim_synergy_stream')
allowed={src/'quad_env.py',src/'common.py',src/'synergy_stream.py',src/'raw/healthy_basis.npz',D.parent/'l1b_living_quadruped/raw/warm.pt'}
def guard(event,args):
 if event=='open' and isinstance(args[0],str):
  p=Path(args[0])
  if not p.is_absolute():p=(D/p).resolve()
  if p.is_relative_to(D.parents[2]) and not p.is_relative_to(D):
   if p not in allowed or args[2]&3:raise PermissionError(str(p))
sys.addaudithook(guard)
def load(name):
 spec=importlib.util.spec_from_file_location(name,src/(name+'.py'))
 mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
 return mod
load('quad_env')
ref=load('common')
Stream=load('synergy_stream').Stream
np=ref.np
B=dict(np.load(src/'raw/healthy_basis.npz'))
def run(s):
 q=ref.Quad(s);x=q.reset()
 noise,force=ref.weather(s,16500)
 gate=ref.Gate(8)
 policy=Stream(8,128,B,s)
 rows=[]
 for t in range(16500):
  obs=x+noise[t]
  begin=perf_counter_ns()
  h,y=ref.net(obs);base=np.tanh(y)
  active=gate.check(obs)
  probe=13500<=t<15000
  if active:
   if probe:policy.xi=np.zeros_like(policy.w)
   else:policy.tick()
   u=policy.act(h,y)
  else:u=base
  gate.predict(obs,u)
  dt=perf_counter_ns()-begin
  x,v,cap=q.step(u.astype(float),dead=(1,3) if 3000<=t<15000 else (),force=force[t],audit=False)
  begin=perf_counter_ns()
  if active and not probe:policy.update(v)
  us=(dt+perf_counter_ns()-begin)/1000
  rows.append([v,q.d.xmat[1,8],cap,0,active,.13 if active and not probe else 0,0,active and not probe,us,*q.d.qpos[:2],*obs,*u,*base])
 return np.array(rows)
assert not Path('raw/hand.npy').exists()
data=np.stack([run(s) for s in range(301,317)])
np.save('raw/hand.npy',data)
Path('results/hand_access.json').write_text(json.dumps(dict(pid=os.getpid(),sources={str(k):ref.sha(k) for k in allowed}),indent=2))
