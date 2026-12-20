import numpy as np
import mujoco as mj

assert mj.__version__ == "4.0.0"
BODIES = ["Arm4-3D", "Bot6-3D"]


def xml(arm, mass, fric, gain):
    base = '<body pos="0 0 %s">' % (0.73 if arm else 0.395)
    if arm:
        for i, axis in enumerate(["0 0 1", "0 1 0", "1 0 0", "0 1 0"]):
            base += f'<body pos="{0.14 if i else 0} 0 0"><joint name="j{i}" axis="{axis}"/><geom fromto="0 0 0 .14 0 0"/>'
        base += '<site name="tip" pos=".14 0 0"/>' + "</body>" * 4
    else:
        base += '<freejoint/><geom type="box" size=".21 .16 .045" mass="%s"/>' % (
            1.1 * mass
        )
        for i, (x, y) in enumerate([(0.18, 0.16), (0.18, -0.16), (-0.21, 0)]):
            base += f'<body pos="{x} {y} 0"><joint name="j{2 * i}" axis="0 1 0"/><geom fromto="0 0 0 0 0 -.14"/><body pos="0 0 -.14"><joint name="j{2 * i + 1}" axis="1 0 0"/><geom fromto="0 0 0 0 0 -.14"/></body></body>'
    motors = "".join(
        f'<motor joint="j{i}" gear="{gain * (3.6 if arm else 1.9)}"/>'
        for i in range(4 if arm else 6)
    )
    return f"""<mujoco><compiler angle="radian"/><option timestep=".005" integrator="implicitfast" gravity="0 0 -9.81"/>
    <default><joint limited="true" range="-1.22 1.22" damping=".32" armature=".012" stiffness="{2 if arm else 4.5}"/>
    <geom contype="1" conaffinity="1" type="capsule" size=".028" mass="{0.12 * mass}" friction="{fric} .01 .001" solref=".01 1"/></default>
    <worldbody><geom type="plane" size="0 0 .1"/>{base}</body></worldbody><actuator>{motors}</actuator></mujoco>"""


class World:
    def __init__(self, b, seed, pre=False, variant=0):
        self.arm = b == 0
        self.n = n = 4 if self.arm else 6
        r = np.random.default_rng(seed)
        self.port = r.permutation(n)
        self.sign = r.choice([-1, 1], n)
        self.qidx = r.permutation(n)
        self.r = np.random.default_rng(seed + 10000 * pre + variant * 100000)
        self.m = m = mj.MjModel.from_xml_string(
            xml(self.arm, *(self.r.uniform(0.85, 1.15, 3) if pre else [1] * 3))
        )
        self.d = d = mj.MjData(m)
        if not self.arm:
            axis = self.r.normal(size=2)
            d.qpos[3:7] = [0.98, *(axis / np.linalg.norm(axis) * 0.199), 0]
            d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
        mj.mj_forward(m, d)
        self.initial = self.depth()
        assert self.initial == 0
        self.pending = np.zeros(n)
        self.goal()

    def depth(self):
        return max([0.0] + [-c.dist for c in self.d.contact if 0 in c.geom])

    def goal(self):
        if self.arm:
            tmp = mj.MjData(self.m)
            tmp.qpos[:] = self.r.uniform(-0.78, 0.78, 4)
            mj.mj_forward(self.m, tmp)
            self.g = tmp.site_xpos[0].copy()
        else:
            self.g = np.r_[1.0, 0.30, self.r.uniform(-0.25, 0.25, 2)]

    def sense(self):
        d = self.d
        q = d.qpos[-self.n :][self.qidx]
        dq = d.qvel[-self.n :][self.qidx]
        if self.arm:
            p = d.site_xpos[0]
            error = np.linalg.norm(self.g - p)
            x = np.r_[p, q, dq / 8]
        else:
            gravity = -d.xmat[1, 6:9]
            p = np.r_[-gravity[2], d.xpos[1, 2], d.qvel[:2]]
            error = (
                1
                - p[0]
                + abs(self.g[1] - p[1])
                + np.linalg.norm(self.g[2:] - p[2:])
                + (abs(q) > 1.04).mean()
            )
            x = np.r_[p, q, dq / 8, gravity, d.qvel[3:6] / 8, d.qvel[2]]
        return x, error, (abs(q) > 1.04).mean()

    def step(self, a, stage, inject=False):
        d = self.d
        motor = self.sign * a[self.port]
        d.ctrl[:] = -0.5 * self.pending + 0.16 if stage == 3 else self.pending
        self.pending = motor
        d.xfrc_applied[-1, :3] = self.r.normal(size=3) * (0.18 if stage != 2 else 1.8)
        hist = []
        for _ in range(4):
            mj.mj_step(self.m, d)
            if inject:
                d.qfrc_actuator[:] = inject.normal(0, 1e6, self.m.nv)
            hist.append(np.r_[d.qpos, d.qvel, self.depth()])
        mj.mj_forward(self.m, d)
        if inject:
            d.qfrc_actuator[:] = inject.normal(0, 1e6, self.m.nv)
        return hist


# Task loss supplied by environment, on normalized observations
def objective(x, g, n):
    if n == 4:
        return (x[:, :3] - g).norm(dim=1)
    return (
        1
        - x[:, 0].clamp(-1, 1)
        + abs(x[:, 1] - 0.3)
        + (x[:, 2:4] - g[:, 2:]).norm(dim=1)
        + ((x[:, 4:10].abs() - 1.04) * 30).sigmoid().mean(1)
    )
