import numpy as np, mujoco as mj, json
from pathlib import Path

assert mj.mj_versionString() == "4.0.0"
tiny = ["Snake3", "Snake4", "Biped4"]
zoo = tiny + ["Snake6", "Snake8", "Quad8", "Hex12"]


import sys, hashlib

M = Path(__file__).resolve().parent.parent / "m1_mujoco_soup_prior"
sys.path.insert(0, str(M))
import soup_3d as old

names = zoo[1:2] + zoo[3:]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def checked(file):
    p = M / file
    assert sha(p) + "  " + file in (M / "checksums.sha256").read_text().splitlines()
    return p


def depth(d):
    return max([0.0] + [-c.dist for c in d.contact])


class Body(old.Body):
    def __init__(self, *args, lift=True):
        super().__init__(*args)
        self.before = h = depth(self.d)
        if h and lift:
            self.d.qpos[2] += h + 0.002
            mj.mj_forward(self.m, self.d)
        self.start = depth(self.d)
        if lift:
            assert self.start == 0

    @property
    def x(self):
        return self.d.subtree_com[1, 0] * 1000


def check():
    out = {}
    for name in names:
        args = (name, 1, 0, 200)
        a, b = old.Body(*args), Body(*args, lift=False)
        err = 0.0
        for u in a.r.uniform(-1, 1, (200, a.m.nu)):
            for v, w in zip(
                (*a.step(u), a.d.qpos, a.d.qvel), (*b.step(u), b.d.qpos, b.d.qvel)
            ):
                err = max(err, float(abs(v - w).max()))
        assert err == 0
        out[name] = err
    return out


if __name__ == "__main__":
    Path("physics_check.json").write_text(json.dumps(check()))


class World(Body):
    def __init__(self, name, seed, k):
        super().__init__(name, seed, 0 if seed < 3 else 504, k)
        self.mu = self.m.geom_friction[:, 0].copy()
        self.gear = self.m.actuator_gear[:, 0].copy()
        self.hit = np.random.default_rng([seed, k, 405]).choice(
            self.m.nu, 2, replace=False
        )

    def switch(self, ice, flip=True):
        self.m.geom_friction[:, 0] = 0.10 if ice else self.mu
        self.m.actuator_gear[:, 0] = self.gear
        if ice and flip:
            self.m.actuator_gear[self.hit, 0] *= -1
        mj.mj_forward(self.m, self.d)

    def move(self, u):
        self.d.ctrl[:] = u
        h = []
        for _ in range(4):
            mj.mj_step(self.m, self.d)
            h.append(depth(self.d))
        mj.mj_forward(self.m, self.d)
        return h + [depth(self.d)]

    def pose(self):
        return (
            self.d.subtree_com[1, :2].copy(),
            self.d.xmat[1].reshape(3, 3)[:2, 0].copy(),
            self.d.xmat[1, 8],
        )

    def geometry(self):
        p = self.m.body_pos[2:].copy()
        p[1::2, :2] = p[::2, :2]
        return p[:, 0], np.sign(p[:, 1]), self.m.jnt_axis[1:, 2]
