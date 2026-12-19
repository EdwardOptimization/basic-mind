import numpy as np, mujoco as mj, json
from pathlib import Path

assert mj.mj_versionString() == "4.0.0"
tiny = ["Snake3", "Snake4", "Biped4"]
zoo = tiny + ["Snake6", "Snake8", "Quad8", "Hex12"]


def vec(x):
    return " ".join(map(str, x))


class Body:
    def __init__(self, name, seed, split, k):
        n = int("".join(filter(str.isdigit, name)))
        snake = name.startswith("Snake")
        self.r = np.random.default_rng([seed, split, zoo.index(name), k])
        u = self.r.uniform
        L = u(0.115, 0.155)
        root = 0.09 if snake else 0.17
        h = 0.05 if snake else 1.7 * L + 0.038
        xml = f'''<mujoco><compiler angle="radian"/><option timestep=".005" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
    <default><geom friction="{u(0.45, 1.15)} .005 .0001" solref=".01 1" contype="1" conaffinity="2"/></default>
    <worldbody><geom type="plane" size="0 0 .1" contype="2" conaffinity="1"/>
    <body pos="0 0 {h}"><freejoint/><geom type="capsule" size="{0.033 if snake else 0.061}" fromto="{-root} 0 0 {root} 0 0" mass="{u(0.25, 0.45) if snake else u(0.65, 1.1)}"/>'''
        motors = ""
        self.A = np.zeros((n, n), np.float32)
        for i in range(n):
            if snake:
                pos = [root if not i else L, 0, 0]
                end = [L, 0, 0]
                axis = "0 1 0" if i % 2 == 0 else "0 0 1"
                if i:
                    self.A[i, i - 1] = 1
            else:
                side = 1 if i % 4 < 2 else -1
                pos = (
                    end
                    if i % 2
                    else [
                        np.linspace(-0.14, 0.14, n // 4)[i // 4] if n > 4 else 0,
                        side * 0.045,
                        0,
                    ]
                )
                end = [
                    (-0.35 if i % 2 else 0.35) * L,
                    side * L * (0.15 if i % 2 else 0.72),
                    -L * (0.95 if i % 2 else 0.75),
                ]
                axis = "0 1 0" if i % 2 else "1 0 0"
                if i % 2:
                    self.A[i, i - 1] = 1
                else:
                    self.A[i, :i:2] = 1
            xml += f'<body pos="{vec(pos)}"><joint name="j{i}" axis="{axis}" range="-1.22 1.22" armature=".003" stiffness="{u(0.55, 0.95)}" damping="{u(0.075, 0.12)}"/><geom type="capsule" size=".026" fromto="0 0 0 {vec(end)}" mass="{u(0.11, 0.2)}"/>'
            motors += f'<motor joint="j{i}" gear="{u(1.7, 2.3)}"/>'
            if not snake and i % 2:
                xml += "</body></body>"
        self.xml = (
            xml
            + "</body>" * (1 + n * snake)
            + "</worldbody><actuator>"
            + motors
            + "</actuator></mujoco>"
        )
        self.m = m = mj.MjModel.from_xml_string(self.xml)
        self.d = d = mj.MjData(m)
        d.qpos[7:] = u(-0.04, 0.04, n)
        self.depth = 0
        mj.mj_forward(m, d)

    def obs(self):
        d, m = self.d, self.m
        R = d.xmat[2:].reshape(-1, 3, 3).copy()
        f = np.zeros(m.nu + 2)
        buf = np.empty(6)
        for j, c in enumerate(d.contact):
            mj.mj_contactForce(m, d, j, buf)
            f[m.geom_bodyid[max(c.geom)]] += abs(buf[0])
            self.depth = max(self.depth, -c.dist)
        v = np.empty((m.nu, 6))
        for i in range(m.nu):
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, i + 2, v[i], 1)
        s = np.c_[
            d.qpos[7:],
            d.qvel[6:] / 10,
            -R[:, 2],
            v[:, 3:] / 2,
            v[:, :3] / 10,
            f[2:] / 50,
        ]
        assert (
            np.isfinite(s).all()
            and abs(d.qpos).max() < 50
            and not d.warning.number.any()
        )
        return s.astype("f"), R.astype("f")

    def depth_now(self):
        return max(0.0, -self.d.contact.dist.min(initial=0.0))

    def setup(self):
        self.base = self.m.body_mass.copy(), self.m.body_inertia.copy()
        self.d.qpos[2] += self.depth_now() + 1e-8
        mj.mj_forward(self.m, self.d)
        assert self.depth_now() == 0
        return self

    def switch(self, mass, mu):
        m, d = self.m, self.d
        state = np.r_[d.qpos, d.qvel, d.time]
        m.body_mass[:] = mass * self.base[0]
        m.body_inertia[:] = mass * self.base[1]
        m.geom_friction[:, 0] = mu
        mj.mj_setConst(m, mj.MjData(m))
        mj.mj_forward(m, d)
        assert np.array_equal(state, np.r_[d.qpos, d.qvel, d.time])

    def step(self, a):
        self.d.ctrl[:] = a
        depths = []
        for _ in range(4):
            mj.mj_step(self.m, self.d)
            depths.append(self.depth_now())
        mj.mj_forward(self.m, self.d)
        depths.append(self.depth_now())
        return *self.obs(), depths


def twitch(args):
    name, seed, k = args
    b = Body(name, seed, 0 if seed < 3 else 505, k).setup()
    b.switch(*np.exp(b.r.uniform(np.log([0.5, 0.03]), np.log([3, 1.5]))))
    s, r = b.obs()
    S, R, A, D = [s], [r], [], []
    for i in range(200):
        if i % 4 == 0:
            a = b.r.uniform(-0.67, 0.67, len(s)).astype("f")
        s, r, d = b.step(a)
        S.append(s)
        R.append(r)
        A.append(a)
        D.append(d)
    return S, R, A, b.A, D


def data(seed):
    from multiprocessing import Pool

    with Pool(6) as pool:
        for name in tiny:
            arr = list(
                map(
                    np.asarray,
                    zip(*pool.map(twitch, [(name, seed, k) for k in range(48)])),
                )
            )
            print(seed, name, arr[-1].max(), flush=True)
            np.savez(("dev" if seed < 3 else "raw") + f"/{seed}_{name}.npz", *arr)


if __name__ == "__main__":
    for seed in [1, 2]:
        data(seed)
