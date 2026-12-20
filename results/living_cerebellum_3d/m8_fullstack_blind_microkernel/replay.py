import copy
import numpy as np
from soup_3d_m8 import Body, mj, depth


def equal(a, b):
    assert np.array_equal(a, b) and np.asarray(a).tobytes() == np.asarray(b).tobytes()


def replay(seed, name, folder="raw"):
    c, e, a, z = [
        dict(np.load(f"{folder}/{seed}_{name}_{stage}.npz")) for stage in "CEAB"
    ]
    b, n = c["p"].shape
    split = 9 if seed >= 31 else 0
    r = np.random.default_rng([seed, split, n, 982])
    P = np.stack([r.permutation(n) for _ in range(b)])
    S = r.choice([-1, 1], (b, n))
    total = 0
    for k in range(b):
        w = Body(name, seed, split, k)
        assert w.start == c["start"][k] == 0
        equal(w.obs()[0], c["obs"][0, k])
        for v, count in [(c, 1), (e, 1), (a, 4), (z, 4)]:
            source = copy.copy(w.d)
            for l in range(count):
                j = k + b * l
                w.d = copy.copy(source)
                polarity = S[k].copy()
                if v is c:
                    commands = v["cmd"][:, k]
                else:
                    equal(w.d.subtree_com[1, :2], v["initial"][j])
                    commands = np.empty_like(v["u"][:, j])
                    commands[:, c["p"][k]] = v["u"][:, j] * c["h"][k]
                for i, u in enumerate(commands):
                    if v is z and i in (400, 800, 1200):
                        polarity[v["fault"][k]] *= -1
                    w.d.ctrl[:] = u[P[k]] * polarity
                    depths = []
                    for _ in range(4):
                        mj.mj_step(w.m, w.d)
                        depths.append(depth(w.d))
                    mj.mj_forward(w.m, w.d)
                    depths.append(depth(w.d))
                    equal(depths, v["depth"][i, j])
                    equal(w.obs()[0], v["obs"][i + 1, j] if v is c else v["s"][i, j])
                    if v is not c:
                        equal(w.d.subtree_com[1, :2], v["xy"][i, j])
                        r = w.d.xmat[1]
                        assert np.arctan2(r[3], r[0]) == v["yaw"][i, j]
                    total += 1
                if not l:
                    end = copy.copy(w.d)
            w.d = end
    print("replay", seed, name, total, flush=True)
    return total
