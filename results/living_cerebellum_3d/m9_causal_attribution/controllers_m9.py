from model_m9 import *
from pathlib import Path

# kp,kd,feedforward,window,regularisation,recall,MPC amplitude,W learning rate
classic = [
    [1.85, 0.64, 0.36, 12, 0.001, 0.55, 0, 0],
    [2.6, 0.74, 0.4, 20, 0.003, 0.75, 0, 0],
    [1.4, 0.48, 0.32, 8, 0.0004, 0.65, 0, 0],
    [3, 0.86, 0.45, 32, 0.004, 0.5, 0, 0],
]
neural = [
    [1.85, 0.64, 0.36, 12, 0.001, 0.55, 0.12, 0.08],
    [2.6, 0.74, 0.4, 20, 0.003, 0.75, 0.08, 0.05],
    [1.4, 0.48, 0.32, 8, 0.0004, 0.65, 0.17, 0.1],
    [3, 0.86, 0.45, 32, 0.004, 0.5, 0.06, 0.03],
]


def network(seeds, a):
    net = Net(12 if a == 3 else 13).cuda().eval().requires_grad_(False)
    weights = [
        t.load(
            Path("dev" if i < 3 else "raw") / f"{i}_A{a}.pt",
            weights_only=True,
            map_location="cuda",
        )
        for i in seeds
    ]
    params = {k: t.stack([w[k] for w in weights]) for k in weights[0]}

    def predict(x, u, A):
        def call(w, x, u, A):
            return t.func.functional_call(net, w, (x, u, A))

        if len(seeds) == 1:
            return call(weights[0], x, u, A)
        return tuple(
            o.flatten(0, 1)
            for o in t.vmap(call)(
                params, *[v.unflatten(0, (len(seeds), -1)) for v in (x, u, A)]
            )
        )

    return predict


def shell(x, u):
    r = ((red(x) - 0.94) / 0.12).clamp(0, 1)
    r = r * r * (3 - 2 * r)
    return (1 - r) * u.clamp(-0.52, 0.52) - r * (
        0.45 * x[..., 0] + 0.5 * x[..., 1]
    ).tanh()


class Controller:
    def __init__(self, seeds, a, arms, grid, b, net=None):
        self.a = a
        self.mask = T(b.mask)
        self.A = T(b.A)
        self.net = net
        self.ad = T(np.isin(arms, [2, 3, 5, 6]))[:, None]
        self.sl = T(np.isin(arms, [3, 6]))[:, None]
        (
            self.kp,
            self.kd,
            self.ff,
            self.win,
            self.reg,
            self.recall,
            self.amp,
            self.lr,
        ) = T(grid).T[:, :, None]
        self.g = t.ones_like(self.mask)
        self.bias = t.zeros_like(self.mask)
        self.prior_delta = self.bias
        self.prev_cmd = self.bias
        self.prev = self.bias
        self.u = self.bias
        self.last = self.bias
        self.memory = bool(self.sl.any())
        self.learn = bool(self.ad.any())
        if self.memory:
            self.bank = t.stack([self.g, self.g * 0, self.g * 0], -1)
            self.count = t.zeros_like(self.bank)
            self.count[..., 0] = 1
        if self.learn:
            self.hist = t.zeros((*self.mask.shape, 32, 5), device="cuda")
        if net and self.learn:
            self.W = t.zeros(
                (*self.mask.shape, 12 if a == 3 else 13, 14 if a == 3 else 15),
                device="cuda",
            )

    def estimate(self, i, x):
        u = self.u if self.a != 2 else self.last
        y = x[..., 12] if self.a != 3 else x[..., 1] - self.prev[..., 1]
        if self.net:
            v = self.g * u + self.bias
            du = t.eye(8, device="cuda") * 0.06
            U = t.cat([v[:, None], v[:, None] + du, v[:, None] - du], 1)
            p, _ = self.net(
                self.prev[:, None].expand(-1, 17, -1, -1), U, self.A[:, None]
            )
            J = (p[:, 1:9] - p[:, 9:]).diagonal(dim1=1, dim2=2).mT / 0.12
            J[..., 11:] = 0
            f = t.cat([self.prev, v[..., None], t.ones_like(v[..., None])], -1)
            e = x - p[:, 0] - (self.W @ f[..., None]).squeeze(-1)
            delta = (J * e).sum(-1) / (0.005 + J.square().sum(-1))
            if self.a == 3:
                y = v + delta.clamp(-1, 1)
            else:
                y = (
                    0.9 * y + 0.1 * (v + delta.clamp(-1, 1))
                    if self.a == 1
                    else 0.9 * y + 0.1 * (self.g * u + self.bias + self.prior_delta)
                )
            self.prior_delta = delta.clamp(-1, 1)
            self.W += (
                self.ad[:, :, None, None]
                * self.lr[:, :, None, None]
                * (e - J * delta[..., None]).clamp(-0.4, 0.4)[..., None]
                * f[..., None, :]
                / (1 + f.square().sum(-1)[..., None, None])
            )
        self.hist = t.roll(self.hist, 1, 2)
        self.hist[:, :, 0] = t.stack(
            [u, y, self.prev[..., 0], self.prev[..., 1], t.ones_like(u)], -1
        )
        if i % 4:
            return
        U, Y, Q, V, Z = self.hist.unbind(-1)
        w = (t.arange(32, device="cuda") < self.win[..., None]) * Z
        n = w.sum(-1).clamp_min(1)

        def avg(z):
            return (z * w).sum(-1) / n

        def center(z):
            return z - avg(z)[..., None]

        h = center(U)
        z = center(Y)
        if self.a == 3 and not self.net:
            q, d = center(Q), center(V)
            aa = avg(q * q) + 0.0002
            bb = avg(d * d) + 0.0002
            ab = avg(q * d)
            det = aa * bb - ab**2
            aq = avg(q * h)
            ad = avg(d * h)
            h = (
                h
                - ((bb * aq - ab * ad) / det)[..., None] * q
                - ((aa * ad - ab * aq) / det)[..., None] * d
            )
            z = z / 0.47
        var = avg(h * center(U))
        g = (avg(h * z) + self.reg * self.g) / (var + self.reg)
        ok = (
            (var > self.reg * 0.4)
            & (n >= 4)
            & (g.abs() > 0.13)
            & self.ad.bool()
            & self.mask.bool()
        )
        g = g.sign() * g.abs().clamp(0.24, 1.65)
        if self.a != 3:
            self.bias = t.where(ok, (avg(Y) - g * avg(U)).clamp(-0.16, 0.16), self.bias)
        if self.memory:
            dist = (self.bank - g[..., None]).abs().masked_fill(self.count == 0, 9)
            near, j = dist.min(-1)
            hit = near < 0.29
            j = t.where(hit, j, self.count.argmin(-1))
            take = (
                (j[..., None] == t.arange(3, device="cuda"))
                & ok[..., None]
                & self.sl.bool()[..., None]
            )
            old = (self.bank * take).sum(-1)
            self.bank = t.where(
                take,
                t.where(
                    hit[..., None], 0.93 * self.bank + 0.07 * g[..., None], g[..., None]
                ),
                self.bank,
            )
            self.count += take
            g = t.where(hit & self.sl.bool(), g + self.recall * (old - g), g)
        self.g = t.where(ok, g, self.g)

    @t.no_grad()
    def act(self, i, x, ref, noise):
        if i and self.learn:
            self.estimate(i, x)
        g = self.g[:, None]
        bias = self.bias[:, None] if self.net else 0

        def policy(s, r, delta):
            e = (
                self.kp[:, None] * (r - s[..., 0])
                - self.kd[:, None] * s[..., 1]
                + self.ff[:, None] * r
            )
            return (shell(s, e + delta) / g).clamp(-0.65, 0.65) * self.mask[:, None]

        if not self.net:
            out = policy(x[:, None], ref[:, 0:1], 0)[:, 0]
        else:
            s = x[:, None].expand(-1, noise.size(1), -1, -1)
            cost = 0
            for j in range(5):
                r = ref[:, j : j + 1]
                u = policy(s, r, self.amp[:, None] * noise)
                if j == 0:
                    first = u
                v = (
                    self.prev_cmd[:, None].expand_as(u)
                    if self.a == 3 and not j
                    else last
                    if self.a == 3
                    else u
                ) * g + bias
                p, h = self.net(s, v, self.A[:, None])
                if self.learn:
                    f = t.cat([s, v[..., None], t.ones_like(v[..., None])], -1)
                    p = p + (self.W[:, None] @ f[..., None]).squeeze(-1)
                s = p
                last = u
                tilt = 1 + s[:, :, 0, 4]
                cost = cost + (0.94**j) * (
                    1.4 * tilt
                    + 6 * F.relu(tilt - 0.25) ** 2
                    + (
                        (
                            3 * (s[..., 0] - r) ** 2
                            + 0.35 * h.sigmoid()
                            + 0.02 * u.square()
                        )
                        * self.mask[:, None]
                    ).sum(-1)
                    / self.mask.sum(-1, True)
                )
            out = (first * (-cost / 0.04).softmax(1)[..., None]).sum(1)
        self.prev = x
        self.last = self.u
        self.u = self.prev_cmd if self.a == 3 else out
        self.prev_cmd = out
        assert not out.requires_grad and not t.is_grad_enabled()
        return out

    prev_cmd = None
