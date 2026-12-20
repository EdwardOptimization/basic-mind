import torch as t, numpy as np, hashlib, pathlib

t.set_num_threads(1)
G = pathlib.Path("../g2_meta_local_dna")
HASH = {
    "raw/evolved_dna.pt": "f21c8fa15d1de9545ff7f48c3431b3d1c46f22091390d07a1183a00c96620e96",
    "raw/random_dna.pt": "570138f796d1e99dd35bd21711fe1b772f806ddab211825dbecd320ebdd3f2d3",
    "dna.py": "a498845726745a04c7db9000da53b05441f6fbb6f0931256b7d92c650d32d8c0",
}
for name, h in HASH.items():
    assert hashlib.sha256((G / name).read_bytes()).hexdigest() == h
dna = {}
exec((G / "dna.py").read_bytes(), dna)
P = [t.load(G / name, map_location="cpu", weights_only=True) for name in list(HASH)[:2]]
assert all(p.numel() == 229 and p.element_size() == 4 for p in P)


@t.no_grad()
def ecm(z, grad, m, v, c, lr, dissolved=False):
    m.lerp_(grad, 0.10)
    diff = grad - m
    v.lerp_(diff * diff, 0.08)
    snr = (m.square() / (v + 1e-12)).clamp_max_(5.0)
    # Shared maturity for gating. Only the effective stiffness enters the step.
    c.add_(((1 - c) - 0.8 * snr * c) / 300).clamp_(0.1, 1.0)
    effective = 0.1 if dissolved else c
    step = lr * m / (effective * (v.sqrt() + 1e-7))
    z.sub_(step.clamp_(-0.002, 0.002))
    return snr


LR = [0.016, 0.016, 0.012, 0.003]


class Param:
    def __init__(self, x, k):
        self.x = x.requires_grad_()
        self.target = x.detach().clone()
        self.k = k
        self.lr = LR[k]
        self.h = t.zeros((*x.shape, 3))
        if k == 3:
            self.h[..., 2] = 0.25
        if k == 2:
            self.opt = t.optim.AdamW([x], lr=self.lr)

    @t.no_grad()
    def update(self, mod):
        x = self.x
        if self.k == 2:
            self.opt.step()
        elif self.k == 3:
            ecm(x, x.grad, *self.h.unbind(-1), self.lr)
        else:
            y, self.h = dna["step"](P[self.k], x, x.grad, self.h, mod, self.lr)
            x.copy_(y)
        x.grad = None
        self.target.lerp_(x, 0.05)


def q(x, a, w):
    z = t.cat((x, a * (3.5 if a.shape[1] == 6 else 1)), 1)
    return -(z @ w).reshape(-1, 2, 4).square().sum(-1)


class Agent:
    def __init__(self, n, k, seed):
        t.manual_seed(seed)
        self.r = np.random.default_rng(seed + 800)
        self.n = n
        self.static = k == 4
        if k == 4:
            k = 2
        d = 10 + 3 * n
        self.mem = np.zeros(d - 4, "f")
        if self.static:
            d += len(self.mem)
        self.a = Param(t.randn(d, n) * 0.015, k)
        self.c = Param(t.randn(d + n, 8) * 0.16, k)
        self.buf = np.zeros((5000, 2 * d + n + 4), "f")
        self.i = self.j = 0
        self.noise = np.zeros(n)
        self.sur = 1.0
        self.last = []

    def act(self, z, frozen):
        if self.static:
            self.mem += 0.18 * (z[3:] - self.mem)
            z = np.concatenate((z, self.mem))
        x = np.append(z, np.float32(1))
        f = x.copy()
        if self.n == 6:
            f[3:-1] *= 0.08
        a = np.tanh(f @ self.a.x.detach().numpy())
        if self.n == 6:
            a = 0.88 * z[9 + 2 * self.n : 9 + 3 * self.n] * 10 + 0.12 * (0.37 * a)
        if frozen:
            return x, a
        sample = self.r.normal(size=self.n)
        oldnoise = self.noise
        self.noise = 0.94 * self.noise + 0.341 * sample
        if self.n == 6:
            self.noise = 0.98 * oldnoise + 0.199 * sample
        amp = 0.018 + 0.29 * min(1, self.sur)
        if self.n == 6:
            return x, np.clip(a + 0.026 * amp * self.noise, -0.37, 0.37)
        return x, np.clip(a + amp * self.noise, -1, 1)

    def learn(self, x, u, y, cost):
        self.last.append((x, u))
        if len(self.last) < 9:
            return
        old, b = self.last.pop(0)
        if np.array_equal(old[:3], x[:3]):
            self.buf[self.i % len(self.buf)] = np.concatenate(
                (old, b, [-cost], y, y[3:6] / 0.12)
            )
            self.i += 1
        if (
            self.i < 64
            or self.i % (2 if self.n == 6 else 4)
            or not np.array_equal(old[:3], x[:3])
        ):
            return
        self.j += 1
        d = len(x)
        X, A, R, Y, H = t.from_numpy(
            self.buf[self.r.integers(min(self.i, len(self.buf)), size=96)]
        ).split([d, self.n, 1, d, 3], 1)
        if self.n == 6:
            X[:72, :3] = t.rand(72, 3) * 2 - 1
            Y[:72, :3] = X[:72, :3]
            R[:72, 0] = -(X[:72, :3] - H[:72]).square().sum(1)
            X[:, 3:-1] *= 0.08
            Y[:, 3:-1] *= 0.08
        v = (Y @ self.a.target).tanh() * (1 if self.n == 4 else 0.37)
        target = R + 0.06 * q(
            Y, (v + 0.04 * t.randn_like(v)).clamp(-1, 1), self.c.target
        ).amin(1, keepdim=True)
        td = q(X, A, self.c.x) - target
        loss = td.square().mean()
        mod = loss.detach().tanh()
        self.sur = 0.96 * self.sur + 0.04 * min(1, loss.item() ** 0.5)
        loss.backward()
        self.c.update(mod)
        if self.j % 2 == 0:
            a = (X @ self.a.x).tanh() * (1 if self.n == 4 else 0.37)
            (
                -q(X, a, self.c.x.detach())[:, 0].mean()
                + (0.045 if self.n == 4 else 0.23) * a.square().sum(1).mean()
            ).backward()
            self.a.update(mod)
