import mujoco as mj
import numpy as np


def xml():
    legs = act = ""
    for i, (x, y) in enumerate([(1, -1), (1, 1), (-1, -1), (-1, 1)]):
        legs += f'''<body pos="{x * 0.155} {y * 0.115} 0">
        <joint name="h{i}" axis="0 1 0"/>
        <geom fromto="0 0 0 0 {y * 0.081} -.065"/>
        <body pos="0 {y * 0.081} -.065"><joint name="k{i}" axis="1 0 0"/>
        <geom fromto="0 0 0 0 {y * 0.035} -.119"/>
        </body></body>'''
        for j in "hk":
            act += f'<position joint="{j}{i}" kp="16" forcerange="-4 4"/>'
    return f"""<mujoco model="Quad8-3D"><compiler angle="radian"/>
    <option timestep=".005" gravity="0 0 -9.81" cone="elliptic" iterations="12"/>
    <default><joint range="-.86 .86" damping=".36" armature=".003"/>
    <geom type="capsule" size=".024" mass=".13" friction=".9 .005 .0001" solref=".009 1"/></default>
    <worldbody><geom type="plane" size="0 0 .1"/>
    <body pos="0 0 .212"><freejoint/><geom type="box" size=".17 .115 .045" mass="2"/>{legs}</body>
    </worldbody><actuator>{act}</actuator></mujoco>"""


class Quad:
    def __init__(self, seed):
        self.m = m = mj.MjModel.from_xml_string(xml())
        self.d = mj.MjData(m)
        self.r = np.random.default_rng(seed)
        self.orig = [a.copy() for a in self.fields()]

    def fields(self):
        m = self.m
        return [
            m.body_mass,
            m.body_inertia,
            m.geom_friction,
            m.actuator_gear,
            m.dof_damping,
        ]

    def reset(self, birth=False):
        m, d, r = self.m, self.d, self.r
        for a, b in zip(self.fields(), self.orig):
            a[:] = b
        self.id = r.uniform(-1, 1, 3) if birth else np.zeros(3)
        a, b, c = self.id
        m.body_mass[:] *= 1 + 0.15 * a
        m.body_inertia[:] *= 1 + 0.15 * a
        m.geom_friction[:, 0] *= 1 + 0.20 * b
        m.actuator_gear[:, 0] *= 1 + 0.15 * c
        mj.mj_setConst(m, d)
        mj.mj_resetData(m, d)
        if birth and r.random() < 0.15:
            mj.mju_axisAngle2Quat(
                d.qpos[3:7], np.array([1.0, 0, 0]), r.uniform(-0.13, 0.13)
            )
            d.qpos[2] += 0.035
        mj.mj_forward(m, d)
        assert d.ncon == 0 and min(m.actuator_gear[:, 0]) > 0
        self.prev = np.zeros(8)
        self.spawn()
        return self.obs()

    def spawn(self):
        t = self.r.uniform(-np.pi, np.pi)
        self.goal = self.d.qpos[:2] + self.r.uniform(0.6, 1) * np.array(
            [np.cos(t), np.sin(t)]
        )

    def obs(self):
        d = self.d
        R = d.xmat[1].reshape(3, 3)
        g = self.goal - d.qpos[:2]
        l = np.linalg.norm(g)
        h = R[:2, 0]
        angle = np.arctan2(g[1], g[0]) - np.arctan2(h[1], h[0])
        return np.concatenate(
            (
                d.qpos[7:],
                d.qvel[6:] * 0.05,
                self.prev,
                [R[2, 2]],
                -R[2],
                d.qvel[3:6] * 0.2,
                R.T @ d.qvel[:3],
                [d.qpos[2], np.cos(angle), np.sin(angle), min(2, l)],
            )
        ).astype("f")

    def step(self, u, dead=(), force=0, audit=True):
        d, m = self.d, self.m
        old = np.linalg.norm(self.goal - d.qpos[:2])
        d.ctrl[:] = self.prev * 0.68
        m.actuator_gear[:, 0] = 1
        m.dof_damping[6:] = 0.36
        if dead:
            m.actuator_gear[list(dead), 0] = 0
            m.dof_damping[np.array(dead) + 6] = 10
        d.xfrc_applied[1, :3] = force
        self.pen = 0.0
        if audit:
            for i in range(4):
                mj.mj_step(m, d)
                if hasattr(self, "hook"):
                    self.hook(d, i)
                if d.ncon:
                    self.pen = max(self.pen, -d.contact.dist.min())
        else:
            mj.mj_step(m, d, nstep=4)
        self.prev = u.copy()
        new = np.linalg.norm(self.goal - d.qpos[:2])
        cap = new < 0.22
        if cap:
            self.spawn()
        return self.obs(), (old - new) * 50, int(cap)
