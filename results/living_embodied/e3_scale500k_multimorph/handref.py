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


def life(seed):
    q = Quad(seed)
    obs = q.reset()
    wx, force = weather(seed, 16500)
    gate = Gate(8)
    s = Stream(8, 128, B, seed)
    log = np.zeros((16500, 32))
    for t, row in enumerate(log):
        x = obs + wx[t]
        active = gate.check(x)
        h, y = net(x)
        base = np.tanh(y)
        pure = 13500 <= t < 15000
        if active:
            if pure:
                s.xi = np.zeros_like(s.w)
            else:
                s.tick()
            u = s.act(h, y)
        else:
            u = base
        gate.predict(x, u)
        obs, v, hit = q.step(
            u, dead=(1, 3) if 3000 <= t < 15000 else (), force=force[t], audit=False
        )
        if active and not pure:
            s.update(v)
        row[:4] = v, hit, q.d.xmat[1, 8], active
        row[9:12] = q.d.qpos[:3]
        row[12] = abs(s.w).sum()
        row[15] = active and not pure
        row[16:24] = u
        row[24:] = base
    np.save(f"tmp/hand_{seed}.npy", log)
    return seed


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        print(list(pool.map(life, range(101, 109))))
    if os.getenv("E3_VERIFY")=="1":
        old=json.loads(Path("raw/hand_hashes.json").read_text())
        assert all(sha(ref/f)==value for f,value in old.items())
        sys.exit(0)
    Path("raw/hand_hashes.json").write_text(
        json.dumps(
            {
                f: sha(ref / f)
                for f in ["common.py", "synergy_stream.py", "raw/healthy_basis.npz"]
            },
            indent=2,
        )
    )
