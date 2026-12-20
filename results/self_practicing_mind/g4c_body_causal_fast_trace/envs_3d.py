from morph_gen import *


def depth(d):
    return max(0.0, -d.contact.dist.min(initial=0.0))


class Env:
    def __init__(self, seed, n, T=1000):
        self.m = m = model(seed, n)
        self.d = d = mj.MjData(m)
        mj.mj_forward(m, d)
        low = min(
            d.geom_xpos[i, 2]
            - abs(d.geom_xmat[i, 8]) * m.geom_size[i, 1]
            - m.geom_size[i, 0]
            for i in range(2, m.ngeom)
        )
        d.qpos[2] += 0.002 - low
        mj.mj_forward(m, d)
        assert depth(d) == 0
        r = np.random.default_rng(seed + 1234567)
        self.enc, self.port = r.permutation(n), r.permutation(n)
        self.sign = r.choice([-1.0, 1.0], n)
        self.bad = -1
        self.onset = T // 2
        self.fault_port = int(r.integers(n))
        self.prev = np.zeros(n)
        self.t = 0
        self.goals = r.uniform(
            [-0.48, -0.48, 0.128, -0.32, -0.32],
            [0.48, 0.48, 0.305, 0.32, 0.32],
            (20, 5),
        )
        self.goals[:, 2] = np.where(
            r.random(20) < 0.5, r.uniform(0.13, 0.17, 20), r.uniform(0.26, 0.31, 20)
        )
        self.last = np.zeros(n)
        self.applied = np.zeros(n)

    def obs(self):
        d = self.d
        R = d.xmat[1]
        mj.mj_subtreeVel(self.m, d)
        v = d.subtree_linvel[1]
        z = d.subtree_com[1, 2]
        self.actual = np.array([-R[6], -R[7], z, v[0], v[1]])
        goal = self.goals[min(19, self.t // 50)]
        err = (goal - self.actual) / [0.25, 0.25, 0.055, 0.32, 0.32]
        self.score = float(R[8] > 0.5) * np.exp(-err.dot(err) / 5)
        vel = d.qvel[6:][self.enc]
        x = np.stack(
            [
                d.qpos[7:][self.enc],
                vel * 0.15,
                (vel - self.last) * 0.5,
                self.applied,
                self.prev,
            ],
            1,
        )
        return x.astype("f"), np.concatenate(
            (err, self.actual, d.qvel[3:6], [R[8]])
        ).astype("f")

    def step(self, u, record=False):
        d = self.d
        if self.t == self.onset:
            self.bad = self.fault_port
        cmd = self.prev * self.sign
        if self.bad >= 0:
            cmd[self.bad] *= -0.5
        d.ctrl[self.port] = cmd
        self.last = d.qvel[6:][self.enc]
        self.applied, self.prev = self.prev, u.copy()
        self.t += 1
        if record:
            self.log = []
            for i in range(4):
                mj.mj_step(self.m, d)
                self.log.append(np.concatenate((d.qpos, d.qvel, [depth(d)])))
        else:
            mj.mj_step(self.m, d, nstep=4)
        mj.mj_forward(self.m, d)
        return self.obs()


def torso(a):
    d = a.d
    return np.r_[d.qvel[3:6], d.xmat[1].reshape(3, 3).T @ d.qvel[:3]].astype(
        "f"
    ) * np.array([3, 3, 5, 20, 20, 20], "f")
