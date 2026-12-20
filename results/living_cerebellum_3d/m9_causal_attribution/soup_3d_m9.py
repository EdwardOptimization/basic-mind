import numpy as np, mujoco as mj, json
from pathlib import Path

assert mj.mj_versionString() == "4.0.0"
tiny = ["Snake3", "Snake4", "Biped4"]
zoo = tiny + ["Snake6", "Snake8", "Quad8", "Hex12"]


def vec(x):
    return " ".join(map(str, x))


import ctypes as ct

test = ["Worm5", "Tripod6", "Mantis7"]
zoo = tiny + test


def depth(d):
    return max(0.0, float(-d.contact.dist.min(initial=0)))


class Body:
    def __init__(self, name, seed, split, k, lift=True):
        n = int("".join(filter(str.isdigit, name)))
        snake = name.startswith(("Snake", "Worm"))
        self.r = np.random.default_rng([seed, split, zoo.index(name), k])
        u = self.r.uniform
        L = u(0.115, 0.155)
        root = 0.09 if snake else 0.17
        h = 0.05 if snake else 1.7 * L + 0.038
        xml = f'''<mujoco><compiler angle="radian"/><option timestep=".005" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
    <default><geom friction="{u(0.45, 1.15)} .005 .0001" solref=".01 1" contype="1" conaffinity="3"/></default>
    <worldbody><geom type="plane" size="0 0 .1" contype="2" conaffinity="1"/>
    <body pos="0 0 {h}"><freejoint/><geom type="capsule" size="{0.033 if snake else 0.061}" fromto="{-root} 0 0 {root} 0 0" mass="{u(0.25, 0.45) if snake else u(0.65, 1.1)}"/>'''
        if name == "Mantis7":
            xml = xml.replace("-0.17 0 0 0.17", "-0.24 0 0 0.10").replace(
                'mass="', 'mass="1.32" user="'
            )
        motors = ""
        self.A = np.zeros((n, n), np.float32)
        for i in range(n):
            mass = u(0.11, 0.2)
            if name == "Worm5":
                pos = end if i else [root, 0, 0]
                end = [L * [1, 0.81, 1.21, 0.94, 1.13][i], 0.006 * (-1) ** i, 0]
                axis = ".19 1 .23" if i % 2 == 0 else "-.15 .24 1"
            elif name == "Tripod6":
                j = i // 2
                a = j * 2 * np.pi / 3 + 0.13
                r = np.array([np.cos(a), np.sin(a), 0])
                pos = (
                    end
                    if i % 2
                    else r * (0.074 + 0.005 * j) + [0.013, -0.008, 0.003 * j]
                )
                end = L * (
                    r * ([0.85, 0.74, 0.8][j] if i % 2 == 0 else -0.17)
                    + [0, 0, -0.85 - 0.015 * i]
                )
                axis = vec([*r[:2], 0.12] if i % 2 == 0 else [-r[1], r[0], 0.09])
            elif name == "Mantis7":
                pos = (
                    end
                    if i in (1, 3, 5)
                    else {
                        0: [0.16, 0, 0],
                        2: [-0.08, 0.046, 0],
                        4: [-0.072, -0.047, 0],
                        6: [-0.153, 0.025, 0],
                    }[i]
                )
                end = L * np.array(
                    [
                        [1.21, 0.12, -0.72],
                        [0.45, -0.09, -1.06],
                        [-0.41, 0.63, -0.81],
                        [0.17, 0.23, -0.96],
                        [0.18, -0.73, -0.74],
                        [-0.41, -0.18, -1.01],
                        [-0.26, 0.14, -1.79],
                    ][i]
                )
                axis = [
                    ".13 1 .15",
                    "0 1 .22",
                    "1 .2 0",
                    "0 1 .1",
                    "1 0 .3",
                    ".1 1 0",
                    "1 .25 .1",
                ][i]
                if i == 6:
                    mass *= 2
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
            xml += f'<body pos="{vec(pos)}"><joint name="j{i}" axis="{axis}" range="-1.22 1.22" armature=".003" stiffness="{u(0.55, 0.95)}" damping="{u(0.075, 0.12)}"/><geom type="capsule" size=".026" fromto="0 0 0 {vec(end)}" mass="{mass}"/>'
            motors += f'<motor joint="j{i}" gear="{u(1.7, 2.3)}"/>'
            if not snake and i % 2:
                xml += "</body></body>"
            if name == "Mantis7" and i == 6:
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


lib = ct.CDLL("./phys.so")
lib.step.restype = None


class Batch:
    def __init__(self, keys):
        self.ws = w = [Body(*k) for k in keys]
        self.B = b = len(w)
        self.ptr = [
            (ct.c_void_p * b)(*[getattr(x, f)._address for x in w]) for f in "md"
        ]
        self.A = np.zeros((b, 8, 8), "f")
        self.mask = np.zeros((b, 8), "f")
        self.p = np.tile(np.arange(8), (b, 1))
        self.f = np.ones_like(self.mask)
        for i, x in enumerate(w):
            n = x.m.nu
            self.A[i, : n + 1, : n + 1] = x.A
            self.mask[i, 1 : n + 1] = 1
            p = x.r.permutation(n) + 1
            if np.all(p == np.arange(n) + 1):
                p = np.roll(p, 1)
            self.p[i, 1 : n + 1] = p
            self.f[i, x.r.choice(n, 2, False) + 1] = [-1, 0.45]
        self.row = np.arange(b)[:, None]
        self.inv = self.p.argsort(1)
        self.A = self.A[self.row, self.p][self.row, :, self.p].transpose(0, 2, 1).copy()

    def step(self, u=None, a=1):
        v = (
            np.zeros_like(self.mask)
            if u is None
            else np.ascontiguousarray(u[self.row, self.inv], dtype="f")
        )
        s = np.zeros((self.B, 8, 13), "f")
        l = np.zeros((self.B, 6))
        lib.step(
            self.B,
            *self.ptr,
            *[ct.c_void_p(x.ctypes.data) for x in (v, s, l)],
            int(u is not None),
            int(a != 3),
        )
        assert np.isfinite(s).all() and np.isfinite(l).all() and not l[:, 5].any()
        return s[self.row, self.p], l
