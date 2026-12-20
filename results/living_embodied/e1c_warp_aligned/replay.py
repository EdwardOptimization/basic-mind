"""Second simulator path, using the whitelisted environment and raw control records."""

from isolate import guard

guard()
import sys, numpy as np, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import types
quad_env=types.ModuleType("quad_env")
exec(Path("../l1e_lowdim_synergy_stream/quad_env.py").read_text(),vars(quad_env))


def replay(job):
    name, s, log = job
    q = quad_env.Quad(s)
    q.reset()
    rng = np.random.default_rng(20000 + s)
    rng.normal(size=(16500, 38))
    forces = rng.normal(size=(16500, 3)) * 0.2
    forces[1500:3000] *= 10
    maximum = 0.0

    def torque(d, k):
        nonlocal maximum
        maximum = max(maximum, abs(d.qfrc_actuator[7]), abs(d.qfrc_actuator[9]))

    q.hook = torque
    shadow = np.random.default_rng(90000 + s)
    err = np.zeros(4)
    for t, r in enumerate(log):
        damaged = 3000 <= t < 15000
        u = r[16:24].astype("f")
        if 2999 <= t < 14999 and name == "shadow":
            u[[1, 3]] = shadow.uniform(-1, 1, 2)
        x, v, hit = q.step(
            u, dead=(1, 3) if damaged else (), force=forces[t], audit=damaged
        )
        assert hit == r[1], (s, t, hit, r[1])
        err = np.maximum(
            err,
            [
                abs(v - r[0]),
                abs(q.d.xmat[1, 8] - r[2]),
                max(abs(q.d.qpos[:3] - r[9:12])),
                maximum,
            ],
        )
        assert err.max() < 1e-8, (s, t, err)
    return dict(
        arm=name, seed=s, v_abs=err[0], up_abs=err[1], pos_abs=err[2], torque=err[3]
    )


def main():
    jobs = []
    for name in (
        "EvoDNA-WarpAligned",
        "Explore-Frozen",
        "RandomDNA",
        "Frozen-Base",
        "L1e-HandRef",
        "shadow",
    ):
        arm = "EvoDNA-WarpAligned" if name == "shadow" else name
        if arm != "L1e-HandRef":
            t = np.load("raw/" + arm + ".npz")["trace"]
        for i, s in enumerate(range(101, 109)):
            log = np.load(f"raw/hand_{s}.npy") if arm == "L1e-HandRef" else t[i]
            jobs.append((name, s, log))
    with ProcessPoolExecutor(16) as pool:
        results = list(pool.map(replay, jobs))
    Path("raw/replay.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
