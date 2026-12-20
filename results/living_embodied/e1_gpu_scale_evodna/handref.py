"""Isolated historical arm. No imports from the main controller."""

import sys, os, hashlib, json
from pathlib import Path

ref = Path("../l1e_lowdim_synergy_stream").resolve()
sys.path.insert(0, str(ref))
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
    np.save(f"raw/hand_{seed}.npy", log)
    return seed


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        print(list(pool.map(life, range(101, 109))))
    Path("raw/hand_hashes.json").write_text(
        json.dumps(
            {
                f: sha(ref / f)
                for f in ["common.py", "synergy_stream.py", "raw/healthy_basis.npz"]
            },
            indent=2,
        )
    )
