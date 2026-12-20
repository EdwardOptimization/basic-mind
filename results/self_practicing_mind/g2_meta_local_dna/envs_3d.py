import numpy as np
import mujoco as mj

assert mj.__version__ == "4.0.0"
BODIES = ["Arm4-3D", "Bot6-3D"]


def xml(arm, mass, fric, gain):
    base = '<body pos="0 0 %s">' % (0.73 if arm else 0.47)
    if arm:
        for i, axis in enumerate(["0 0 1", "0 1 0", "1 0 0", "0 1 0"]):
            base += f'<body pos="{0.14 if i else 0} 0 0"><joint name="j{i}" axis="{axis}"/><geom fromto="0 0 0 .14 0 0"/>'
        base += '<site name="tip" pos=".14 0 0"/>' + "</body>" * 4
    else:
        base += '<freejoint/><geom type="box" size=".21 .16 .045" mass="%s"/>' % (
            1.1 * mass
        )
        for i, (x, y) in enumerate([(0.18, 0.16), (0.18, -0.16), (-0.21, 0)]):
            base += f'<body pos="{x} {y} 0"><joint name="j{2 * i}" axis="0 1 0"/><geom fromto="0 0 0 0 0 -.16"/><body pos="0 0 -.16"><joint name="j{2 * i + 1}" axis="1 0 0"/><geom fromto="0 0 0 0 0 -.16"/></body></body>'
    motors = "".join(
        f'<motor joint="j{i}" gear="{gain * (3.6 if arm else 1.9)}"/>'
        for i in range(4 if arm else 6)
    )
    return f"""<mujoco><compiler angle="radian"/><option timestep=".005" integrator="implicitfast" gravity="0 0 -9.81"/>
    <default><joint limited="true" range="-1.22 1.22" damping=".32" armature=".012" stiffness="{2 if arm else 4.5}"/>
    <geom contype="1" conaffinity="1" type="capsule" size=".028" mass="{0.12 * mass}" friction="{fric} .01 .001" solref=".007 1"/></default>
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
            self.g = np.array(
                [1.0, self.r.uniform(0.22, 0.34), *self.r.uniform(-0.218, 0.218, 2)]
            )

    def sense(self):
        d = self.d
        q = d.qpos[-self.n :][self.qidx]
        v = d.qvel[-self.n :][self.qidx] / 8
        if self.arm:
            return np.concatenate((d.site_xpos[0], q, v))
        return np.concatenate(
            ([d.xmat[1, 8], d.xpos[1, 2]], -d.xmat[1, 6:8], q, v, d.qvel[:6] / 5)
        )

    def step(self, a, injury, force, inject=None):
        d = self.d
        d.ctrl[:] = -0.5 * self.pending + 0.16 if injury else self.pending
        self.pending = self.sign * a[self.port]
        d.xfrc_applied[-1, :3] = force
        hist = []
        for _ in range(4):
            mj.mj_step(self.m, d)
            if inject is not None:
                d.qfrc_actuator[:] = inject.normal(0, 1e6, self.m.nv)
            hist.append(np.concatenate((d.qpos, d.qvel, [self.depth()])))
        mj.mj_forward(self.m, d)
        if inject is not None:
            d.qfrc_actuator[:] = inject.normal(0, 1e6, self.m.nv)
        hist[-1][-1] = max(hist[-1][-1], self.depth())
        return hist


def cost(x, g):
    if g.shape[-1] == 3:
        return (x[..., :3] - g).norm(dim=-1)
    return (
        1
        - x[..., 0].clamp(-1, 1)
        + 5 * abs(x[..., 1] - g[..., 1])
        + (x[..., 2:4] - g[..., 2:]).norm(dim=-1)
    )


def score(x, g):
    if g.shape[-1] == 3:
        return np.linalg.norm(x[..., :3] - g, axis=-1)
    return (
        1
        - x[..., 0]
        + 5 * abs(x[..., 1] - g[..., 1])
        + np.linalg.norm(x[..., 2:4] - g[..., 2:], axis=-1)
    )
