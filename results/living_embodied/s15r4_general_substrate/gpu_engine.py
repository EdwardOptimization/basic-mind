"""Batched Warp runtime for the two fixed-width XMLs. One graph per control tick."""

import runtime
import numpy as np
import warp as wp
import mujoco as mj
import mujoco_warp as mw
from warp_brain import A, I, T, Brain
from atlas import Atlas, command, update

wp.set_module_options({"enable_backward": False})
Vec10 = wp.types.vector(10, wp.float32)
Q = wp.array2d(dtype=wp.quat)
F = wp.array2d(dtype=wp.spatial_vector)
G = wp.array2d(dtype=Vec10)
Ints = wp.array(dtype=int)


def init():
    assert __debug__ and (mj.__version__, mw.__version__, wp.__version__) == (
        "4.2.0",
        "4.2.0",
        "1.20.1",
    )
    wp.init()
    wp.set_device("cuda:0")


@wp.func
def rotation(q: wp.quat):
    # mjw stores wxyz, despite the Warp quaternion type.
    return wp.quat_to_matrix(wp.quat(q[1], q[2], q[3], q[0]))


@wp.kernel
def set_actuators(
    job: I, state: I, n: int, gear: F, gain: G, bias: G, damp: A, calm: int
):
    i = wp.tid()
    t = state[i, 0]
    if t == 0 or t == 3000 or t == 15000:
        field = job[i, 0]
        hurt = calm == 0
        mask = int(0)
        if hurt:
            if field == 0:
                mask = 10
            if field == 1:
                mask = 160
            if field == 3:
                mask = 40
        state[i, 1] = mask
        for j in range(n):
            bad = ((mask >> j) & 1) != 0
            kp = 4.8 if hurt and field == 2 and (j & 1) == 1 else 16.0
            gear[i, j][0] = 0.0 if bad else 1.0
            gain[i, j][0] = kp
            bias[i, j][1] = -kp
            damp[i, 6 + j] = 10.0 if bad else 0.36


@wp.kernel
def observe(
    job: I,
    state: I,
    wx: T,
    q: A,
    v: A,
    rot: Q,
    ctrl: A,
    force: F,
    n: int,
    mode: int,
    x: A,
    eps: A,
    flags: I,
    last: A,
):
    i = wp.tid()
    t = state[i, 0]
    seed = job[i, 1]
    y = 3 * n
    mult = 1.0
    R = rotation(rot[i, 1])
    for j in range(n):
        x[j, i] = q[i, 7 + j]
        x[n + j, i] = 0.05 * v[i, 6 + j]
        x[2 * n + j, i] = last[j, i]
        ctrl[i, j] = last[j, i]
        eps[j, i] = wx[seed, t, 50 + j]
    x[y, i] = R[2, 2]
    wind = wp.spatial_vector()
    for j in range(3):
        x[y + 1 + j, i] = -R[2, j]
        x[y + 4 + j, i] = 0.2 * v[i, 3 + j]
        x[y + 7 + j, i] = R[0, j] * v[i, 0] + R[1, j] * v[i, 1] + R[2, j] * v[i, 2]
        wind[j] = mult * wx[seed, t, 62 + j]
    force[i, 1] = wind
    x[y + 10, i] = q[i, 2]
    for j in range(11):
        # joint observations are handled below
        x[y + j, i] += mult * wx[seed, t, y + j]
    for j in range(y):
        x[j, i] += mult * wx[seed, t, j]
    flags[0, i] = 1
    flags[1, i] = 1


@wp.kernel
def inspect_step(
    n: int,
    st: I,
    errors: I,
    nacon: Ints,
    nefc: Ints,
    overflow: Ints,
    torque: A,
    rot: Q,
    audit: int,
):
    i = wp.tid()
    errors[i, 0] = wp.max(errors[i, 0], nacon[0])
    errors[i, 1] = wp.max(errors[i, 1], nefc[i])
    if (overflow[i] & 1536) != 0:
        errors[i, 5] = 1
    if (overflow[i] & ~1536) != 0 or not wp.isfinite(rot[i, 1][0]):
        errors[i, 2] = 1
    mask = st[i, 1]
    if audit != 0 and mask != 0:
        for j in range(n):
            if ((mask >> j) & 1) != 0:
                errors[i, 3] += 1
                if torque[i, 6 + j] != 0.0:
                    errors[i, 4] += 1


@wp.kernel
def upright(rot: Q, slots: I):
    i = wp.tid()
    if not (rotation(rot[i, 1])[2, 2] > 0.0):
        slots[i, 4] = 1


class Engine:
    def __init__(self, body, W):
        self.stream = wp.Stream()
        self.W = W
        self.body = body
        self.n = n = {"quad": 8, "crawler": 6}[body]
        self.brain = Brain(W, n, "B")
        c = mj.MjModel.from_xml_path(str(runtime.XML / (body + ".xml")))
        assert (
            c.nu == n
            and c.opt.timestep == 0.005
            and c.opt.cone == 1
            and c.opt.solver == 2
            and c.opt.iterations == 12
        )
        c.opt.cone = 0
        self.m = m = mw.put_model(c)
        m.opt.warn_overflow = 0
        self.nj = 48 if n == 8 else 40
        self.d = mw.make_data(c, nworld=W, njmax=self.nj, naconmax=6 * W)
        for name in (
            "actuator_gear",
            "actuator_gainprm",
            "actuator_biasprm",
            "dof_damping",
        ):
            a = getattr(m, name)
            assert a.shape[0] == 1
            arr = wp.array(np.repeat(a.numpy(), W, axis=0), dtype=a.dtype)
            assert arr.shape[0] == W and arr.strides[0] > 0
            setattr(m, name, arr)
        self.wx = wp.zeros((4, 9000, 65))
        self.go = wp.zeros((4, 30, 3))
        self.jobs = wp.zeros((W, 4), dtype=int)
        self.state = wp.zeros((W, 2), dtype=int)
        self.errors = wp.zeros((W, 6), dtype=int)
        self.atlas = Atlas(W)
        self.graph = {}

    def reset(self, dna, jobs, wx, go):
        self.wx.assign(wx)
        self.go.assign(go)
        self.jobs.assign(jobs)
        self.state.zero_()
        self.errors.zero_()
        self.brain.birth(dna, jobs[:, 2])
        self.atlas.reset()
        self.actuators()
        mw.reset_data(self.m, self.d)
        mw.forward(self.m, self.d)

    def actuators(self, calm=1):
        m = self.m
        wp.launch(
            set_actuators,
            self.W,
            [
                self.jobs,
                self.state,
                self.n,
                m.actuator_gear,
                m.actuator_gainprm,
                m.actuator_biasprm,
                m.dof_damping,
                calm,
            ],
        )

    def control(self):
        d, b = self.d, self.brain
        self.actuators()
        wp.launch(
            observe,
            self.W,
            [
                self.jobs,
                self.state,
                self.wx,
                d.qpos,
                d.qvel,
                d.xquat,
                d.ctrl,
                d.xfrc_applied,
                self.n,
                1,
                b.x,
                b.eps,
                b.flags,
                b.out,
            ],
        )
        wp.launch(
            command,
            self.W,
            [self.state, self.jobs, self.n, b.x, b.b, b.cmd, self.go, *self.atlas.args],
        )
        b.tick()

    def finish(self):
        wp.launch(
            update, self.W, [self.state, self.jobs, self.brain.cmd, *self.atlas.args]
        )

    def tick(self, audit):
        d = self.d
        self.control()
        for _ in range(4):
            mw.step(self.m, d)
            wp.launch(upright, self.W, [d.xquat, self.atlas.slots])
            wp.launch(
                inspect_step,
                self.W,
                [
                    self.n,
                    self.state,
                    self.errors,
                    d.nacon,
                    d.nefc,
                    d.overflow,
                    d.qfrc_actuator,
                    d.xquat,
                    int(audit),
                ],
            )
        self.finish()

    def capture(self, args):
        self.reset(*args)
        self.tick(True)
        wp.synchronize()
        with wp.ScopedStream(self.stream):
            for audit in [True, False, "controller"]:
                with wp.ScopedCapture() as cap:
                    if audit == "controller":
                        self.control()
                        self.finish()
                    else:
                        self.tick(audit)
                self.graph[audit] = cap.graph

    def collect(self, L, audit):
        st = self.state.numpy()
        e = self.errors.numpy().copy()
        ov = self.d.overflow.numpy().reshape(-1)
        e[:, 2] |= (ov & ~1536) != 0
        e[:, 5] |= (ov & 1536) != 0
        val = self.atlas.values.numpy().astype("d")
        up = self.atlas.slots.numpy()[:, 5].astype("d")
        stats = [
            self.W,
            int(e[:, 0].max()),
            int(e[:, 1].max()),
            int(e[:, 2].sum()),
            int(e[:, 3].sum()),
            int(e[:, 4].sum()),
            int(e[:, 5].sum()),
        ]
        assert (
            (st[:, 0] == L * 50).all()
            and np.isfinite(val).all()
            and np.isfinite(self.d.qpos.numpy()).all()
        )
        assert (
            stats[1] <= 6 * self.W and stats[2] <= self.nj and stats[3] == stats[5] == 0
        ), stats
        expected = 0
        b = self.brain
        assert not st[:, 1].any()
        for x in [
            self.d.qvel,
            self.d.qacc,
            b.syn,
            b.ch,
            b.osc,
            b.cen,
            b.out,
            b.energy,
            b.h,
            b.agc,
            b.f,
        ]:
            assert np.isfinite(x.numpy()).all()
        energy = b.energy.numpy().astype("d").mean(axis=0) / (L * 50)
        assert stats[4] == expected, (stats, expected)
        return np.column_stack((up / L + (up == L), val[:, 2] * 2 / L, energy)), stats
