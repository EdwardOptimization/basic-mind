"""Isolated historical arm. No imports from the main controller."""

import sys, os, hashlib, json
from pathlib import Path

ref = Path("../l1e_lowdim_synergy_stream").resolve()
# Import only the whitelisted source files, never historical bytecode.
import types
sys.path.append("/home/quyaonan/miniforge3/lib/python3.12/site-packages")
root=Path.cwd()
permit={ref/n for n in ("common.py","quad_env.py","synergy_stream.py","raw/healthy_basis.npz")}
permit.add(root.parent/"l1b_living_quadruped/raw/warm.pt")
def allowed(event,args):
    if event!="open" or not isinstance(args[0],(str,bytes)):
        return
    path=Path(os.path.abspath(os.fsdecode(args[0])))
    if path.is_relative_to(root.parents[2]) and not path.is_relative_to(root.parents[2]/".venvs/gpu_physics") and not path.is_relative_to(root):
        if path not in permit or args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
            raise PermissionError(path)
sys.addaudithook(allowed)
for name in ("quad_env","common","synergy_stream"):
    path=ref/(name+".py")
    mod=types.ModuleType(name)
    mod.__file__=str(path)
    sys.modules[name]=mod
    exec(compile(path.read_text(),str(path),"exec"),vars(mod))
 
from common import Gate, Quad, net, weather
from synergy_stream import Stream
import numpy as np
from concurrent.futures import ProcessPoolExecutor


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


B = dict(np.load(ref / "raw/healthy_basis.npz"))


import time,subprocess
def hashes():
    return {f:sha(ref/f) for f in ["common.py","synergy_stream.py","raw/healthy_basis.npz"]}
def life(seed):
    assert seed==101 or (601<=seed<=616 and Path("raw/preformal.sha256").exists())
    q = Quad(seed)
    obs = q.reset()
    wx, force = weather(seed, 16500)
    gate = Gate(8)
    s = Stream(8, 128, B, seed)
    log = np.zeros((16500,45))
    r=np.random.default_rng(20000+seed)
    r.normal(size=(16500,38))
    wind=r.normal(size=(16500,3))*.2
    wind[1500:3000]*=10
    assert np.allclose(force,wind,atol=1e-6,rtol=0)
    for t,row in enumerate(log):
        x=obs+wx[t]
        start=time.perf_counter_ns()
        active=gate.check(x)
        h,y=net(x)
        base=np.tanh(y)
        pure=13500<=t<15000
        if active:
            if pure:s.xi=np.zeros_like(s.w)
            else:s.tick()
            u=s.act(h,y)
        else:u=base
        gate.predict(x,u)
        elapsed=time.perf_counter_ns()-start
        obs,v,hit=q.step(u,dead=(1,3) if 3000<=t<15000 else (),force=force[t],audit=True)
        start=time.perf_counter_ns()
        if active and not pure:s.update(v)
        elapsed+=time.perf_counter_ns()-start
        row[:8]=v,q.d.xmat[1,8],active,active and not pure,u.tobytes()!=base.tobytes(),hit,elapsed/1e6,q.pen*1000
        row[8:16]=u
        row[16:31]=q.d.qpos
        row[31:]=q.d.qvel
    assert np.isfinite(log).all() and abs(q.d.time-330)<1e-6
    path='raw/hand_dev.npz' if seed==101 else f'raw/lives/front_L1e-HandRef_{seed}.npz'
    with open(path,'xb') as f:
        np.savez_compressed(f,v=log[:,0],up=log[:,1].astype('f'),gate=log[:,2].astype('f'),update=log[:,3].astype('u1'),diff=log[:,4].astype('u1'),hit=log[:,5].astype('u1'),ms=log[:,6].astype('f'),pen=log[:,7].max(),u=log[:,8:16].astype(u.dtype),state=np.array(hashlib.sha256(log[:,16:].tobytes()).hexdigest()))
    return seed,str(u.dtype),str(force.dtype)
if __name__=='__main__':
    if sys.argv[1]=='dev':
        Path('raw/hand_hashes.json').write_text(json.dumps(hashes(),indent=2))
        print(life(101))
    else:
        assert hashes()==json.loads(Path('raw/hand_hashes.json').read_text())
        if sys.argv[1]=='formal':
            subprocess.run(['sha256sum','--quiet','-c','raw/preformal.sha256'],check=True)
            with ProcessPoolExecutor(8) as p:print(list(p.map(life,range(601,617))))
