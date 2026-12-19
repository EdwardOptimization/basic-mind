import os, sys
from pathlib import Path

os.environ.update(
    CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_CACHE_DISABLE="1", TMPDIR=str(Path.cwd())
)
sys.path.append(str(Path("../m2_3d_blind_loco").resolve()))
from run_m2 import *


class World(Body):
    def __init__(self, name, seed, k, task):
        split = 0 if seed < 3 else 404
        super().__init__(name, seed, split, 3000 + k + 100 * (task == "B"))
        n = self.m.nu
        p = np.random.default_rng([seed, split, k, n, 401]).permutation(n)
        self.flips = p[: 1 if task == "B" else 2]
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
            m.body_mass[:] *= 2.5
            m.body_inertia[:] *= 2.5
        if r == 2:
            m.geom_friction[:, 0] = 0.04
        if r == 3:
            m.actuator_gear[self.flips, 0] *= -1
        mj.mj_setConst(m, mj.MjData(m))
        mj.mj_forward(m, d)
        assert np.array_equal(state, np.r_[d.qpos, d.qvel, d.time])

    def step(self, u):
        self.d.ctrl[:] = u
        self.samples = []
        for _ in range(4):
            mj.mj_step(self.m, self.d)
            self.samples.append(depth(self.d))
        mj.mj_forward(self.m, self.d)
        self.samples.append(depth(self.d))
        self.depth = max(self.depth, *self.samples)
        return self.obs()
