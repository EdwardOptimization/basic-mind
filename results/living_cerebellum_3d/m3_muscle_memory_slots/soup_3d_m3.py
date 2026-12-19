import os, sys
from pathlib import Path

os.environ.update(
    CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_CACHE_DISABLE="1", TMPDIR=str(Path.cwd())
)
sys.path.append(str(Path("../m2_3d_blind_loco").resolve()))
from run_m2 import *


class World(Body):
    def __init__(self, name, seed, k, task):
        split = 0 if seed < 3 else 403
        super().__init__(name, seed, split, 3000 + k + 100 * (task == "B"))
        n = self.m.nu
        p = np.random.default_rng([seed, split, k, n, 401]).permutation(n)
        self.flips = p[: 1 if task == "B" else 2]
        self.weak = p[2:4]
        self.other = p[3:5]
        self.lock = p[5]
        self.task = task
        self.keys = (
            "body_mass body_inertia geom_friction actuator_gear dof_damping".split()
        )
        self.ref = [getattr(self.m, key).copy() for key in self.keys]

    def switch(self, r):
        m, d = self.m, self.d
        state = np.r_[d.qpos, d.qvel, d.time]
        for key, v in zip(self.keys, self.ref):
            getattr(m, key)[:] = v
        if r == 1:
            m.actuator_gear[self.flips, 0] *= -1
            if self.task == "B":
                m.geom_friction[:, 0] = 0.12
        if r == 2:
            m.geom_friction[:, 0] = 0.08
            m.body_mass[:] *= 2
            m.body_inertia[:] *= 2
            m.actuator_gear[self.weak, 0] *= 0.35
        if r == 3:
            m.actuator_gear[self.other, 0] *= -1
            m.dof_damping[6 + self.lock] *= 12
        mj.mj_setConst(m, mj.MjData(m))
        mj.mj_forward(m, d)
        assert np.array_equal(state, np.r_[d.qpos, d.qvel, d.time])

    def step(self, u):
        self.d.ctrl[:] = u
        for _ in range(4):
            mj.mj_step(self.m, self.d)
            self.depth = max(self.depth, depth(self.d))
        mj.mj_forward(self.m, self.d)
        return self.obs()


def blind(b, rng):
    n = b.m.nu
    idx, p = rng.permutation(n), rng.permutation(n)
    sign = rng.choice([-1, 1], n)
    data = [obs(b, idx)]
    U = rng.uniform(-0.12, 0.12, (150, n))
    for u in U:
        b.step((u[p] * sign)[idx.argsort()])
        data.append(obs(b, idx))
    S, R = map(np.stack, zip(*data))
    P, L, C, K = claim(S, R, U)
    assert np.array_equal(P, p) and np.array_equal(L, sign)
    return idx, K, vertical(S)
