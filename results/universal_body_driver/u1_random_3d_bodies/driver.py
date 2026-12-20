"""50 Hz. Inputs in radians, metres and seconds. No simulator dependencies."""

import numpy as np
from scipy.optimize import linear_sum_assignment


class BlindClaimerKin:
    def __init__(self, n, seed=83):
        rng = np.random.default_rng(seed)
        self.pulse = np.zeros((150, n))
        waves = rng.choice([-0.47, 0.47], (37, n))
        self.pulse[:148] = np.stack([waves, waves, -waves, -waves], 1).reshape(-1, n)
        self.data = []

    def step(self, q, dq):
        self.data.append((q.copy(), dq.copy()))
        if len(self.data) <= 150:
            u = self.pulse[len(self.data) - 1]
            if abs(q).max() > 1.04:
                u *= 0.1
            return u

    def finish(self):
        q, v = np.array(self.data).transpose(1, 0, 2)
        # Sort independent responses before any joint-indexed linear algebra.
        order = np.lexsort(v)
        H = []
        for i in order:
            X = np.column_stack((self.pulse, np.ones(150), q[:-1, i], v[:-1, i]))
            H.append(np.linalg.lstsq(X, np.diff(v[:, i]), rcond=None)[0][:-3])
        H = np.array(H)
        _, wire = linear_sum_assignment(-abs(H))
        h = H[np.arange(len(order)), wire]
        return order, wire, np.sign(h), abs(h)


class KinAdaptiveBase:
    def __init__(self, h):
        self.h = h
        self.g = np.ones_like(h)
        self.buf = np.zeros((len(h), 20, 5))
        self.t = 0
        self.cmd = h * 0

    def step(self, q, v, ref, freeze=False):
        t = self.t
        if t and not freeze:
            self.buf[:, (t - 1) % 20] = np.stack(
                (self.cmd, self.q, self.v, np.ones_like(q), v - self.v), 1
            )
            if t >= 20 and t % 4 == 0:
                X = self.buf[:, :, :4]
                A = X.transpose(0, 2, 1)
                fit = np.linalg.solve(
                    A @ X + np.diag([0.025, 0.01, 0.001, 0.001]), A @ self.buf[:, :, 4:]
                )
                ratio = fit[:, 0, 0] / np.maximum(self.h, 0.5)
                ok = (X[:, :, 0].std(1) > 0.09) & (abs(ratio) > 0.12)
                self.g = np.where(
                    ok, 0.35 * self.g + 0.65 * ratio.clip(-1.6, 1.6), self.g
                )
        self.q, self.v = q.copy(), v.copy()
        self.t += 1
        scale = np.where(self.g < 0, -1.0, 1.0) / abs(self.g).clip(0.42, 1.18)
        out = (2.65 * (ref - q) - 0.098 * v) * scale
        self.cmd = np.where(abs(q) > 1.06, -0.8 * np.sign(q * scale), out).clip(-1, 1)
        return self.cmd


class SelfRighter:
    def __init__(self, n):
        self.rng = np.random.default_rng(24)
        self.n = n
        self.low = self.t = 0
        self.best = -2

    def step(self, z):
        self.low = self.low + 1 if z < 0.15 else 0
        if not self.t and self.low < 25:
            return
        if self.t % 60 == 0:
            a = self.rng.choice([-1.0, 1.0], (2, self.n))
            if self.t == 0 and self.best > -2:
                a = self.saved
            elif self.t % 120 and self.best > -2:
                a = np.where(self.rng.random(a.shape) < 0.72, self.saved, a)
            self.a = a
        if z > self.best:
            self.saved, self.best = self.a, z
        if z > 0.37:
            self.t = self.low = 0
            return
        i = self.t % 60
        self.t += 1
        period = (12, 17, 22, 10)[(self.t // 60) % 4]
        return 1.26 * self.a[i // 30] * (1 if (i // period) % 2 else -1)


class SynergyDiscoverer:
    """60 ticks per trial, 10 transition ticks followed by two periods."""

    def __init__(self, n, parents=None):
        self.rng = np.random.default_rng(31 if parents is None else 51)
        self.n = n
        self.parents = parents
        self.count = 42 if parents is None else 10
        self.bank = [[] for _ in range(3)]
        self.sigma = np.full(3, 0.19)
        self.t = 0

    def propose(self, k):
        if self.parents is None and k < 20:
            if k % 2:
                return self.wave * np.array([[1], [1], [-1]])
            p = self.rng.uniform(-np.pi, np.pi, self.n)
            return np.array(
                [
                    self.rng.uniform(-0.24, 0.24, self.n),
                    0.61 * np.cos(p),
                    0.61 * np.sin(p),
                ]
            )
        j = (k - 20) % 3 if self.parents is None else k % 3
        self.j = j
        if self.parents is not None and k < 3:
            return self.parents[j][1]
        if k >= self.count - (6 if self.parents is None else 3):
            if not hasattr(self, "finalists"):
                self.finalists = [b.copy() for b in self.bank]
                self.bank = [[] for _ in range(3)]
            self.prior = self.finalists[j][int(k >= 39)]
            return self.prior[1]
        return (
            self.bank[j][0][1] + self.rng.normal(0, self.sigma[j], (3, self.n))
        ).clip(-0.76, 0.76)

    def step(self, odom, z, red):
        k, i = divmod(self.t, 60)
        if self.t and (i > 10 or i == 0):
            x, y, w = odom
            self.d += complex(x, y) * np.exp(1j * self.turn)
            self.turn += w
            self.pen += max(0, 0.68 - z) + red
            if i == 0:
                a = abs(self.d)
                scores = (
                    np.array(
                        [a * np.exp(-0.62 * abs(self.turn)), self.turn, -self.turn]
                    )
                    - self.pen * 0.02
                )
                for j, b in enumerate(self.bank):
                    score = scores[j]
                    if hasattr(self, "prior") and j == self.j:
                        score = min(score, self.prior[0])
                    if hasattr(self, "j") and self.j == j and b:
                        self.sigma[j] = np.clip(
                            self.sigma[j] * (1.15 if score > b[0][0] else 0.9),
                            0.08,
                            0.28,
                        )
                    b.append((score, self.wave, np.angle(self.d), self.turn))
                    b.sort(key=lambda x: -x[0])
                    del b[2:]
        if k == self.count:
            return
        if not i:
            self.wave = self.propose(k)
            self.d = 0j
            self.turn = self.pen = 0.0
        self.t += 1
        return target(self.wave, i)

    def skills(self):
        return [b[0] for b in self.bank]


def target(w, t):
    p = 2 * np.pi * (t % 25) / 25
    return (w[0] + w[1] * np.cos(p) + w[2] * np.sin(p)).clip(-0.65, 0.65)


class Driver:
    def __init__(self, n, streams=None):
        # Random stream labels move with motor ports under relabeling.
        self.streams = np.arange(n) if streams is None else np.asarray(streams)
        self.claim = BlindClaimerKin(n)
        self.right = SelfRighter(n)
        self.search = SynergyDiscoverer(n)
        self.skills = None
        self.last = np.zeros(n)
        self.t = 0
        self.progress = []
        self.retries = 0
        self.rng = np.random.default_rng(99)

    def finish_learning(self, q, z, odom):
        """Consume the final measurement before cloning for paired trials."""
        assert self.search.t == self.search.count * 60
        self.search.step(odom, z, float((abs(q) > 1.04).mean()))
        self.skills = self.search.skills()
        self.search = None

    def step(self, q, dq, z, odom, goal, mode="full", freeze=False, adapt=True):
        """z is upright cosine, odom incremental local dx,dy,dyaw, goal bearing,range."""
        if self.claim is not None:
            u = self.claim.step(q, dq)
            if u is not None:
                return u[self.streams]
            self.order, self.wire, self.sign, h = self.claim.finish()
            self.claim = None
            self.base = KinAdaptiveBase(h)
        if mode == "passive":
            return np.zeros_like(q)
        q, v = q[self.order], dq[self.order]
        ref = None
        if self.search:
            ref = self.search.step(odom, z, float((abs(q) > 1.04).mean()))
            if ref is None:
                self.skills = self.search.skills()
                self.search = None
                self.progress = []
        if ref is None:
            angle, dist = goal
            self.progress.append(dist)
            if len(self.progress) > 151:
                self.progress.pop(0)
            if mode == "stand":
                ref = q * 0
            elif mode == "random":
                if self.t % 8 == 0:
                    self.noise = self.rng.uniform(-0.65, 0.65, len(q))
                ref = self.noise
            elif mode != "resume":
                ref = self.right.step(z)
            if ref is None:
                go = self.skills[0]
                err = np.angle(np.exp(1j * (angle - go[2])))
                j = 0 if abs(err) < 0.47 or mode == "go" else (1 if err > 0 else 2)
                ref = target(self.skills[j][1], self.t)
                if (
                    adapt
                    and mode == "full"
                    and len(self.progress) == 151
                    and max(np.diff(self.progress)) < 0.5
                    and self.progress[0] - dist < 0.025
                ):
                    self.search = SynergyDiscoverer(len(q), self.skills)
                    self.retries += 1
            self.t += 1
        self.last = 0.67 * ref + 0.33 * self.last
        u = np.empty_like(q)
        u[self.wire] = self.sign * self.base.step(q, v, self.last, freeze)
        return u[self.streams]
