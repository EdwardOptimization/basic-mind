import numpy as np, mujoco as mj, json
from pathlib import Path

assert mj.mj_versionString() == "4.0.0"
tiny = ["Snake3", "Snake4", "Biped4"]
zoo = tiny + ["Snake6", "Snake8", "Quad8", "Hex12"]


def vec(x):
    return " ".join(map(str, x))


import hashlib, sys

M = Path(__file__).resolve().parent.parent / "m1_mujoco_soup_prior"
sys.path.append(str(M))
import soup_3d as old


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def checked(file):
    p = M / file
    assert sha(p) + "  " + file in (M / "checksums.sha256").read_text().splitlines()
    return p


zoo.append("Alien5")


def depth(d):
    return max(0.0, float(-d.contact.dist.min(initial=0)))


class Body:
    def __init__(self, name, seed, split, k, lift=True):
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
            if name == "Alien5":
                pos = ([0.15, 0, 0], None, [-0.12, 0.045, 0], None, [-0.11, -0.045, 0])[
                    i
                ]
                if pos is None:
                    pos = end
                    self.A[i, i - 1] = 1
                else:
                    self.A[i, :i:2] = 1
                end = L * np.array(
                    [
                        [0.65, 0.08, -0.75],
                        [0.18, -0.12, -0.95],
                        [0.1, 0.73, -0.75],
                        [-0.38, 0.2, -0.95],
                        [-0.18, -0.85, -1.7],
                    ][i]
                )
                axis = ["0 1 0", "0 0 1", "1 0 0", "0 1 0", ".6 .8 0"][i]
            elif snake:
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
            if name == "Alien5" and i == 4:
                xml += "</body>"
        self.xml = (
            xml
            + "</body>" * (1 + n * snake)
            + "</worldbody><actuator>"
            + motors
            + "</actuator></mujoco>"
        )
        self.m = m = mj.MjModel.from_xml_string(self.xml)
        self.A = np.zeros((n + 1, n + 1), np.float32)
        self.A[np.arange(1, n + 1), m.body_parentid[2:] - 1] = 1
        self.d = d = mj.MjData(m)
        d.qpos[7:] = u(-0.04, 0.04, n)
        self.depth = 0
        mj.mj_forward(m, d)

        if lift and depth(d):
            d.qpos[2] += depth(d) + 0.002
            mj.mj_forward(m, d)
        self.start = depth(d)
        assert not lift or self.start == 0

    def injure(self, kind, j):
        if kind == "flip":
            self.m.actuator_gear[j, 0] *= -1
        if kind == "lock":
            self.m.dof_damping[6 + j] *= 15
            self.m.actuator_gear[j, 0] *= 0.05

    def tick(self, a):
        self.d.ctrl[:] = a
        depths = []
        for _ in range(4):
            mj.mj_step(self.m, self.d)
            depths.append(depth(self.d))
        mj.mj_forward(self.m, self.d)
        depths.append(depth(self.d))
        return depths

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
            d.qfrc_actuator[6:] / 2,
        ]
        assert (
            np.isfinite(s).all()
            and abs(d.qpos).max() < 50
            and not d.warning.number.any()
        )
        U = d.xmat[1].reshape(3, 3)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, 1, buf, 0)
        root = np.r_[0, 0, -U[2], buf[3:] @ U / 2, buf[:3] @ U / 10, f[1] / 50, 0]
        return np.vstack([root, s]).astype("f"), np.concatenate([U[None], R])

    def step(self, a):
        self.d.ctrl[:] = a
        mj.mj_step(self.m, self.d, nstep=4)
        mj.mj_forward(self.m, self.d)
        return self.obs()


def check():
    out = {}
    for name in old.zoo:
        args = name, 1, 0, 200
        a, b = old.Body(*args), Body(*args, lift=False)
        for u in a.r.uniform(-1, 1, (200, a.m.nu)):
            s, R = a.step(u)
            b.tick(u)
            for x, y in zip(
                (s, R, a.d.qpos, a.d.qvel),
                (b.obs()[0][1:], b.obs()[1][1:].astype("f"), b.d.qpos, b.d.qvel),
            ):
                assert np.array_equal(x, y)
        out[name] = 0.0
    args = "Alien5", 1, 0, 200
    a, b = Body(*args), Body(*args)
    assert a.m.body_parentid.tolist() == [0, 0, 1, 2, 1, 4, 1] and a.A.sum() == 5
    peak = gap = 0.0
    for i, u in enumerate(a.r.uniform(-1, 1, (200, 5))):
        if i == 100:
            b.injure("flip", 0)
        peak = max(peak, *a.tick(u), *b.tick(u))
        gap = max(gap, float(abs(a.d.qpos[7] - b.d.qpos[7])))
    for i in range(1500):
        peak = max(peak, *a.tick(0))
    speed = float(abs(a.d.qvel).max())
    assert peak < 0.026 and gap > 0.01 and speed < 0.05, (peak, gap, speed)
    return dict(error=out, peak=peak, gap=gap, speed=speed, xml=a.xml)


if __name__ == "__main__":
    Path("physics_check.json").write_text(json.dumps(check()))
