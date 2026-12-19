"""Independent CPU replay of recorded commands, including all substeps."""

import sys, copy

sys.path.append("../m1_mujoco_soup_prior")
import soup_3d as orig
import numpy as np, mujoco as mj


def replay(f):
    seed, task, name = f.stem.split("_")
    seed = int(seed)
    d = dict(np.load(f))
    crawl = task == "B"
    rng = np.random.default_rng([seed, 708, int(crawl), orig.zoo.index(name)])
    peak = 0.0

    def step(b, u):
        nonlocal peak
        b.d.ctrl[:] = u
        for j in range(5):
            if j < 4:
                mj.mj_step(b.m, b.d)
            else:
                mj.mj_forward(b.m, b.d)
            peak = max(peak, max((-c.dist for c in b.d.contact), default=0.0))

    for k in range(12):
        b = orig.Body(name, seed, 403, 3000 + k + 100 * crawl)
        h = max([0.0] + [-c.dist for c in b.d.contact])
        if h:
            b.d.qpos[2] += h + 0.002
            mj.mj_forward(b.m, b.d)
        assert all(c.dist >= 0 for c in b.d.contact)
        n = b.m.nu
        ix = np.random.default_rng([seed, 403, k, n, 401]).permutation(n)
        assert np.array_equal(d["hit"][k], ix[: 1 if crawl else 2])
        if crawl:
            a, p = rng.permutation(n), rng.permutation(n)
            signs = rng.choice([-1, 1], n)
            for u in rng.uniform(-0.12, 0.12, (150, n)):
                step(b, (u[p] * signs)[np.argsort(a)])
        for j in range(k, 48, 12):
            r = copy.deepcopy(b)
            for i, u in enumerate(d["motor"][:, j]):
                switches = (
                    {600: 1, 850: 0, 1100: 1}
                    if crawl
                    else {150: 1, 300: 2, 450: 0, 600: 1, 750: 2, 900: 3}
                )
                if i in switches:
                    regime = switches[i]
                    m = r.m
                    for key in (
                        "geom_friction",
                        "actuator_gear",
                        "dof_damping",
                        "body_mass",
                        "body_inertia",
                    ):
                        getattr(m, key)[:] = getattr(b.m, key)
                    if regime == 1:
                        m.actuator_gear[d["hit"][k], 0] *= -1
                        if crawl:
                            m.geom_friction[:, 0] = 0.12
                    elif regime == 2:
                        m.geom_friction[:, 0] = 0.08
                        m.body_inertia[:] *= 2
                        m.body_mass[:] *= 2
                        m.actuator_gear[ix[2:4], 0] *= 0.35
                    elif regime == 3:
                        m.dof_damping[ix[5] + 6] *= 12
                        m.actuator_gear[ix[3:5], 0] *= -1
                    mj.mj_setConst(m, mj.MjData(m))
                    mj.mj_forward(m, r.d)
                x = r.d.subtree_com[1, 0] * 1000
                step(r, u)
                assert r.d.subtree_com[1, 0] * 1000 - x == d["dx"][i, j], (f, i, j)
                assert np.array_equal(r.obs()[0], d["obs"][i, j]), (f, i, j)
    assert peak == d["depth"].max() and peak < 0.026
    return float(peak)


if __name__ == "__main__":
    from pathlib import Path

    print(replay(Path(sys.argv[1])))
