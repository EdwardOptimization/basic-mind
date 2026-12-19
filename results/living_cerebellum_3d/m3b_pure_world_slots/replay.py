import sys, copy

sys.path.append("../m1_mujoco_soup_prior")
import soup_3d as orig
import numpy as np, mujoco as mj


def replay(f):
    seed, name = f.stem.split("_")
    seed = int(seed)
    d = dict(np.load(f))

    def depth(r):
        return max([0.0] + [-c.dist for c in r.d.contact])

    for k in range(12):
        b = orig.Body(name, seed, 404, 3000 + k)
        assert b.m.opt.timestep == 0.005 and b.m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC
        assert np.all(b.m.geom_solref == [0.01, 1])
        h = depth(b)
        if h:
            b.d.qpos[2] += h + 0.002
            mj.mj_forward(b.m, b.d)
        assert depth(b) == 0
        ix = np.random.default_rng([seed, 404, k, b.m.nu, 401]).permutation(b.m.nu)[:2]
        assert np.array_equal(d["hit"][k], ix)
        for j in range(k, 48, 12):
            r = copy.deepcopy(b)
            m = r.m
            for i, u in enumerate(d["motor"][:, j]):
                if i and i % 180 == 0:
                    a = [0, 1, 2, 0, 1, 2, 3][i // 180]
                    m.body_mass[:] = b.m.body_mass * (2.5 if a == 1 else 1)
                    m.body_inertia[:] = b.m.body_inertia * (2.5 if a == 1 else 1)
                    m.geom_friction[:, 0] = 0.04 if a == 2 else b.m.geom_friction[:, 0]
                    if a == 3:
                        m.actuator_gear[ix, 0] *= -1
                    mj.mj_setConst(m, mj.MjData(m))
                    mj.mj_forward(m, r.d)
                r.d.ctrl[:] = u
                for step in range(5):
                    if step == 4:
                        mj.mj_forward(m, r.d)
                    else:
                        mj.mj_step(m, r.d)
                    assert depth(r) == d["depth"][i, j, step] < 0.026
                assert r.obs()[0].tobytes() == d["obs"][i, j].tobytes()
    return f.name
