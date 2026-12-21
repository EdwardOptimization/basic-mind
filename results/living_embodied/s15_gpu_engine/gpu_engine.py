"""Batched Warp runtime for the two fixed-width XMLs. One graph per control tick."""

import runtime
import numpy as np
import warp as wp
import mujoco as mj
import mujoco_warp as mw
from warp_brain import A, I, T, Brain
from protocol import streams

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
        hurt = t == 3000 and calm == 0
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
    run: A,
    wx: T,
    goals: T,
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
    if t == 0:
        run[i, 0] = goals[seed, 0, 0] + q[i, 0]
        run[i, 1] = goals[seed, 0, 1] + q[i, 1]
        state[i, 2] = 1
    R = rotation(rot[i, 1])
    for j in range(n):
        x[j, i] = q[i, 7 + j]
        x[n + j, i] = 0.05 * v[i, 6 + j]
        x[2 * n + j, i] = last[j, i]
        ctrl[i, j] = 0.68 * last[j, i]
        eps[j, i] = wx[seed, t, 41 + j]
    x[y, i] = R[2, 2]
    wind = wp.spatial_vector()
    for j in range(3):
        x[y + 1 + j, i] = -R[2, j]
        x[y + 4 + j, i] = 0.2 * v[i, 3 + j]
        x[y + 7 + j, i] = R[0, j] * v[i, 0] + R[1, j] * v[i, 1] + R[2, j] * v[i, 2]
        wind[j] = wx[seed, t, y + 14 + j]
    force[i, 1] = wind
    x[y + 10, i] = q[i, 2]
    dx = run[i, 0] - q[i, 0]
    dy = run[i, 1] - q[i, 1]
    run[i, 2] = wp.sqrt(dx * dx + dy * dy)
    ang = wp.atan2(dy, dx) - wp.atan2(R[1, 0], R[0, 0])
    x[y + 11, i] = wp.cos(ang) if mode == 0 else 0.0
    x[y + 12, i] = wp.sin(ang) if mode == 0 else 0.0
    x[y + 13, i] = wp.min(2.0, run[i, 2]) if mode == 0 else 0.0
    for j in range(y + 14):
        x[j, i] += wx[seed, t, j]
    adapt = mode == 1 or t < 13499 or t >= 15000
    flags[0, i] = int(adapt)
    flags[1, i] = int(adapt and (job[i, 2] == 0 or t < 3000))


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
def finish(job: I, state: I, run: A, goals: T, q: A, rot: Q, mode: int):
    i = wp.tid()
    t = state[i, 0]
    dx = run[i, 0] - q[i, 0]
    dy = run[i, 1] - q[i, 1]
    l = wp.sqrt(dx * dx + dy * dy)
    if mode == 0:
        phase = int(0)
        if t >= 1500:
            phase = 1
        if t >= 3000:
            phase = 2
        if t >= 13500:
            phase = 3
        if t >= 15000:
            phase = 4
        if t >= 500:
            run[i, 3 + phase] += run[i, 2] - l
        if l < 0.22:
            s = state[i, 2]
            if s < 2048:
                run[i, 0] = q[i, 0] + goals[job[i, 1], s, 0]
                run[i, 1] = q[i, 1] + goals[job[i, 1], s, 1]
            state[i, 2] += 1
    up = rotation(rot[i, 1])[2, 2]
    if mode == 1:
        run[i, 7] = up
    if up <= 0.0 and state[i, 3] == 0:
        state[i, 3] = t + 1
    if not wp.isfinite(l) or not wp.isfinite(up):
        state[i, 4] = 1
    state[i, 0] = t + 1


class Engine:
    def __init__(
        self,
        body,
        W,
        mode="A",
        start=8201,
        *,
        storm_and_injury=None,
        calm_healthy_only=False,
        audit=True,
    ):
        if storm_and_injury is None:
            storm_and_injury = not calm_healthy_only
        assert storm_and_injury != calm_healthy_only and mode in ("A", "B")
        self.mode = mode
        self.calm = int(calm_healthy_only)
        self.audit = int(audit)
        self.W = W
        self.body = body
        self.n = n = {"quad": 8, "crawler": 6}[body]
        self.brain = Brain(W, n, mode)
        c = mj.MjModel.from_xml_path(str(runtime.XML / (body + ".xml")))
        assert c.nu == n and c.opt.timestep == 0.005
        self.m = m = mw.put_model(c)
        self.d = mw.make_data(c, nworld=W, njmax=48, naconmax=12 * W)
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
        wx, gs = streams(start, n, self.calm)
        self.wx = wp.array(wx.astype("f"), dtype=float)
        self.goals = wp.array(gs.astype("f"), dtype=float)
        self.jobs = wp.zeros((W, 3), dtype=int)
        self.state = wp.zeros((W, 5), dtype=int)
        self.run = wp.zeros((W, 8))
        self.errors = wp.zeros((W, 6), dtype=int)
        self.atlas = None
        if mode == "B":
            from atlas import Atlas

            self.atlas = Atlas(W)
        self.graph = None

    def reset(self, dna, jobs):
        j = np.ascontiguousarray(jobs, "i")
        assert (
            j.shape == (self.W, 3)
            and j.min() >= 0
            and (j[:, 1] < self.wx.shape[0]).all()
        )
        assert (j[:, 0] == 3).all() if self.n == 6 else (j[:, 0] < 3).all()
        self.jobs.assign(j)
        self.state.zero_()
        self.errors.zero_()
        self.run.zero_()
        self.brain.birth(dna)
        if self.atlas:
            self.atlas.reset()
        self.actuators()
        mw.reset_data(self.m, self.d)
        mw.forward(self.m, self.d)

    def actuators(self):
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
                self.calm,
            ],
        )

    def tick(self):
        d = self.d
        b = self.brain
        self.actuators()
        wp.launch(
            observe,
            self.W,
            [
                self.jobs,
                self.state,
                self.run,
                self.wx,
                self.goals,
                d.qpos,
                d.qvel,
                d.xquat,
                d.ctrl,
                d.xfrc_applied,
                self.n,
                int(self.mode == "B"),
                b.x,
                b.eps,
                b.flags,
                b.out,
            ],
        )
        if self.atlas:
            self.atlas.tick(self.state, b)
        b.tick()
        for _ in range(4):
            mw.step(self.m, d)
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
                    self.audit,
                ],
            )
        wp.launch(
            finish,
            self.W,
            [
                self.jobs,
                self.state,
                self.run,
                self.goals,
                d.qpos,
                d.xquat,
                int(self.mode == "B"),
            ],
        )
        if self.atlas:
            self.atlas.finish(self.state, self.run)

    def prepare(self, dna, jobs):
        self.reset(dna, jobs)
        if self.graph is None:
            self.tick()
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                self.tick()
            self.graph = cap.graph
            self.reset(dna, jobs)

    def launch(self, ticks=16500):
        for _ in range(ticks):
            wp.capture_launch(self.graph)

    def collect(self, end=16500):
        st = self.state.numpy()
        e = self.errors.numpy()
        r = self.run.numpy().astype("d")
        assert (st[:, 0] == end).all() and st[:, 2].max() <= 2048 and not st[:, 4].any()
        assert (
            e[:, 0].max() <= 12 * self.W and e[:, 1].max() <= 48 and not e[:, 2].any()
        ), e.max(0)
        assert not e[:, 4].any() and np.isfinite(r).all(), e.max(0)
        self.stats = dict(
            worlds=self.W,
            nacon=int(e[:, 0].max()),
            nefc=int(e[:, 1].max()),
            overflow=int(e[:, 2].sum()),
            checks=int(e[:, 3].sum()),
            nonzero=int(e[:, 4].sum()),
            solver_limit_worlds=int(e[:, 5].sum()),
        )
        if self.atlas:
            values = self.atlas.values.numpy()
            assert np.isfinite(values).all()
            return values
        up = np.where(st[:, 3] == 0, 330, (st[:, 3] - 1) // 50)
        v = r[:, 3:8] * 1000 / [20, 30, 210, 30, 30]
        return np.column_stack(
            (v, up >= 60, up / 330, up == 330, (up == 330) & (v[:, 3] >= 40), e[:, 3])
        )
