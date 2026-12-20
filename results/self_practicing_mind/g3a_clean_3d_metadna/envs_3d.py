import numpy as np, mujoco as mj
from functools import lru_cache


@lru_cache(None)
def model(body):
    bot = body == "Bot6-3D"
    if bot:
        x = '<body pos="0 0 .303"><freejoint/><geom type="cylinder" size=".212 .04" mass="2"/>'
        for i in range(6):
            a = i * np.pi / 3
            x += f'''<body pos="{0.19 * np.cos(a)} {0.19 * np.sin(a)} -.265">
            <joint name="j{i}" type="slide" axis="0 0 -1" range="-.17 .17" damping="24" armature=".08"/>
            <geom type="sphere" size=".035" mass=".12"/></body>'''
        x += "</body>"
    else:
        x = '<body pos="0 0 .52"><joint name="j0" axis="0 0 1"/><geom type="sphere" size=".035"/>'
        for i, (p, r, l) in enumerate(
            [
                ("0 0 .065", -0.72, 0.28),
                (".28 0 0", 1.32, 0.24),
                (".24 0 0", -0.65, 0.16),
            ],
            1,
        ):
            x += f'''<body pos="{p}" euler="0 {r} 0"><joint name="j{i}" axis="0 1 0"/>
            <geom type="capsule" fromto=".035 0 0 {l - 0.035} 0 0" size=".019"/>'''
        x += '<site pos=".16 0 0" size=".005"/></body></body></body></body>'
    actuators = "".join(
        f'<position joint="j{i}" kp="{1250 if bot else 85}" timeconst=".02"/>'
        for i in range(6 if bot else 4)
    )
    return mj.MjModel.from_xml_string(f"""<mujoco><compiler angle="radian"/>
    <option timestep=".002" integrator="implicitfast" iterations="12"><flag filterparent="disable"/></option>
    <default><joint damping="3.4" armature=".016" range="-.69 .69"/><geom mass=".19" friction=".85 .01 .001" solref=".009 1"/></default>
    <worldbody><geom type="plane" size="0 0 .1"/>{x}</worldbody><actuator>{actuators}</actuator></mujoco>""")


class World:
    def __init__(self, body, seed, N):
        self.bot = body == "Bot6-3D"
        self.m = m = model(body)
        self.d = d = mj.MjData(m)
        mj.mj_forward(m, d)
        self.initial = self.pen()
        self.n = n = m.nu
        self.scale = np.array([0.18, 0.18, 0.065] if self.bot else [0.13, 0.22, 0.19])
        self.base = np.array([0, 0, 0.296]) if self.bot else self.xyz().copy()
        w, t, f, s = np.random.SeedSequence(seed).spawn(4)
        w = np.random.default_rng(w)
        self.order = w.permutation(n)
        self.sign = w.choice([-1, 1], n)
        self.inj = w.integers(n)
        t = np.random.default_rng(t)
        goals = []
        for i in range((N + 99) // 100):
            if self.bot:
                g = self.base + self.scale * t.uniform(-1, 1, 3)
            else:
                h = mj.MjData(m)
                h.qpos[:] = t.uniform(-1, 1, 4) * [0.56, 0.39, 0.37, 0.29]
                mj.mj_forward(m, h)
                g = h.site_xpos[0].copy()
            goals.append(g)
        self.goals = np.repeat(goals, 100, axis=0)[:N]
        self.forces = np.random.default_rng(f).normal(size=(N, 3))
        self.forces[::37] *= 5
        self.noise = np.random.default_rng(s).normal(size=(N, 9 + 2 * n))

    def xyz(self):
        d = self.d
        return (
            np.array([d.xmat[1, 2], d.xmat[1, 5], d.qpos[2]])
            if self.bot
            else d.site_xpos[0]
        )

    def pen(self):
        return max(0.0, -self.d.contact.dist.min(initial=0.0))

    def obs(self, i, prev, noisy):
        d = self.d
        z = np.concatenate(
            (
                (self.goals[i] - self.base) / self.scale,
                0.12 * (self.xyz() - self.base) / self.scale,
                0.15 * d.qpos[-self.n :] / (0.15 if self.bot else 0.6),
                0.02 * d.qvel[-self.n :],
                0.03 * (d.qvel[3:6] if self.bot else np.zeros(3)),
            )
        )
        z[3:] += self.noise[i, 3:] * (0.01 if noisy else 0.001)
        return np.concatenate((z, 0.1 * prev)).astype("f")

    def advance(self, i, u, noisy, injured):
        d = self.d
        v = u[self.order] * self.sign
        if injured:
            v[self.inj] = -0.5 * v[self.inj] + 0.25
        d.ctrl[:] = v * (0.16 if self.bot else 0.62)
        d.xfrc_applied[-1, :3] = (
            self.forces[i] * (0.12 if self.bot else 0.045) * (10 if noisy else 1)
        )
        mj.mj_step(self.m, d, nstep=10)
        mj.mj_forward(self.m, d)
        return self.xyz(), d.xmat[1, 8], self.pen()
