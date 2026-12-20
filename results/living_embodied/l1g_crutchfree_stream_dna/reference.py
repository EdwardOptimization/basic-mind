"""HandRef only. Execute upstream classes unmodified in an isolated process."""

import os, sys, types, hashlib, time
from pathlib import Path

root = Path.cwd()
for name in ("TMPDIR", "HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR"):
    os.environ[name] = str(root / ".tmp")
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ref = root.parent / "l1e_lowdim_synergy_stream"


def load(name):
    module = sys.modules[name] = types.ModuleType(name)
    path = ref / (name + ".py")
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


load("quad_env")
c = load("common")
s = load("synergy_stream")
B = dict(np.load(ref / "raw/healthy_basis.npz"))


def run(seed):
    assert seed in range(101, 105)
    q = c.Quad(seed)
    x = q.reset()
    gate = c.Gate(8)
    brain = s.Stream(8, 128, B, seed)
    z = np.zeros((16500, 50))
    obs, wind = c.weather(seed, len(z))

    def audit(d, j):
        if dead:
            row[8] = max(row[8], abs(d.qfrc_actuator[7]), abs(d.qfrc_actuator[9]))

    q.hook = audit
    for i, row in enumerate(z):
        dead = (1, 3) if 3000 <= i < 15000 else ()
        pure = 13500 <= i < 15000
        t = time.perf_counter_ns()
        y = x + obs[i]
        h, a = c.net(y)
        base = np.tanh(a)
        active = gate.check(y)
        u = base
        if active:
            brain.tick()
            if pure:
                brain.xi.fill(0)
            u = brain.act(h, a)
        gate.predict(y, u)
        dt = time.perf_counter_ns() - t
        row[48:] = q.goal
        x, v, cap = q.step(u, dead, wind[i])
        t = time.perf_counter_ns()
        change = 0
        if active and not pure:
            old = brain.w.copy()
            brain.update(v)
            change = np.abs(brain.w - old).sum()
        row[9] = (dt + time.perf_counter_ns() - t) * 1e-6
        row[:5] = [1000 * v, cap, q.d.xmat[1, 8], active, change]
        row[6] = 0.13 if active and not pure else 0
        row[10] = u.tobytes() != base.tobytes()
        row[11:19] = u
        row[19:34] = q.d.qpos
        row[34:48] = q.d.qvel
    return z


if __name__ == "__main__":
    for seed in range(101, 105):
        z = run(seed)
        dest = root / f"raw/L1e-HandRef_{seed}.npy"
        if "--verify" in sys.argv:
            assert np.array_equal(np.delete(z, 9, 1), np.delete(np.load(dest), 9, 1))
        else:
            np.save(dest, z)
    files = [
        ref / k for k in ["common.py", "synergy_stream.py", "raw/healthy_basis.npz"]
    ]
    data = "".join(c.sha(k) + "  " + str(k.relative_to(ref)) + "\n" for k in files)
    if "--verify" in sys.argv:
        assert Path("raw/reference.sha256").read_text() == data
    else:
        Path("raw/reference.sha256").write_text(data)
