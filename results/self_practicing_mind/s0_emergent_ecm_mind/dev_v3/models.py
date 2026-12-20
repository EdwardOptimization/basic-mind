import torch as t
import numpy as np
from envs_3d import objective

ARMS = [
    "S0-BioDNA",
    "S0-ProtoMoE",
    "S0-Dissolved",
    "Online-Adam",
    "Static-RMA",
    "No-Imagination",
]


class Fabric:
    def __init__(self, j, d, n, l, seed):
        self.j, self.d, self.n, self.l = j, d, n, l
        self.size = 2 * (d + n) + 2 * l + 1
        t.manual_seed(seed)
        w = t.randn(128, self.size + n + d + 1) * 0.12
        w[:, self.size :] *= 0.15
        self.w = w.requires_grad_()
        self.m = t.zeros_like(w)
        self.v = t.zeros_like(w)
        self.c = t.full_like(w, 0.1)
        self.s = t.where(t.arange(128) % 5 == 0, 0.85, 0.05)
        self.proto = t.zeros(8, d + n)
        self.count = t.zeros(8)
        self.k = 1
        self.wall = 0
        self.adam = t.optim.AdamW([self.w], lr=0.001) if j in (3, 4) else None
        self.buf = []
        self.e = 0.0
        self.awake = False
        self.clock = 0

    def route(self, h):
        return (h[:, None, :] - self.proto[: self.k]).square().mean(2)

    def recruit(self, h):
        dist, i = self.route(h).min(1)
        i = int(i)
        if self.count[0] and self.k < 8 and (dist.item() > 0.043 or self.wall >= 4):
            i = self.k
            self.k += 1
            self.wall = 0
        self.count[i] += 1
        self.proto[i] += (h[0] - self.proto[i]) / self.count[i]

    def forward(self, x, p, g, h, fixed=False):
        w = self.w.detach() if fixed else self.w
        z = t.cat([x, p, g, g - x[:, : self.l], h, t.ones_like(g[:, :1])], 1)
        a = (z @ w[:, : self.size].T).tanh()
        if self.j == 1:
            i = self.route(h).argmin(1)
            a = a.reshape(-1, 8, 16)[t.arange(len(a)), i]
            return 2 * t.bmm(
                a[:, None], w[:, self.size :].reshape(8, 16, -1)[i]
            ).squeeze(1)
        if self.j not in (3, 4):
            u = a.reshape(-1, 16, 8)
            a = (u * (3 * u.abs()).softmax(2) * 8).flatten(1) * self.s * 1.8
        return a @ w[:, self.size :]

    def act(self, x, p, g, h):
        y = self.forward(x, p, g, h)
        return y[:, : self.n].tanh(), x + y[:, self.n : -1]

    def observe(self, x, p, g, h, a, x1, h1, cost, pred, noise, frozen):
        mse = float((x1 - pred).square().mean())
        self.e = 0.94 * self.e + 0.06 * (cost + 2 * mse**0.5)
        self.awake = False
        self.sleep = self.e < 0.215 and mse < 0.0005
        if frozen:
            return mse
        self.buf.append(
            (x, p, g, h, a, x1, h1, t.tensor([cost], dtype=t.float32), noise)
        )
        if len(self.buf) > 320:
            self.buf.pop(0)
        if self.sleep:
            return mse
        self.clock += 1
        if self.clock % 6 == 0:
            self.awake = True
            if self.j == 1:
                self.recruit(h)
            idx = t.randint(len(self.buf) - 1, (32,)).tolist()
            batch = lambda off: [
                t.cat(v) for v in zip(*(self.buf[i + off] for i in idx))
            ]
            self.learn(*batch(0), future=batch(1) if self.j == 5 else None)
        return mse

    def learn(self, x, p, g, h, a, b, h1, cost, noise, future):
        y = self.forward(x, p, g, h)
        err = (x + y[:, self.n : -1] - b).square().mean(1)
        td = cost + 0.94 * self.forward(b, a, g, h1, True)[:, -1] - y[:, -1]
        if self.j == 5:
            _, _, _, _, a2, b2, h2, cost2, _ = future
            advantage = (
                cost
                + 0.94 * cost2
                + 0.94**2 * self.forward(b2, a2, g, h2, True)[:, -1]
                - y[:, -1]
            )
            policy = (
                advantage.detach() * (y[:, : self.n].tanh() * noise).sum(1)
            ).mean()
        else:
            state = x
            total = 0
            for k in range(6):
                action = self.forward(state, p, g, h)[:, : self.n].tanh()
                state = (
                    state + self.forward(state, p, g, h, True)[:, self.n : -1]
                ).clamp(-3, 3)
                h = 0.8 * h + 0.2 * t.cat([state, action], 1)
                p = action
                total = total + 0.94**k * objective(state, g, self.n)
            total = total + 0.10 * 0.94**6 * self.forward(state, p, g, h, True)[:, -1]
            policy = (total * (-30 * err.detach()).exp()).mean() / 6
        loss = (
            10 * err.mean()
            + 0.002 * td.square().mean()
            + 0.3 * policy
            + 0.055 * y[:, : self.n].square().mean()
        )
        loss.backward()
        self.update()
        self.w.grad = None

    @t.no_grad()
    def update(self):
        if self.adam:
            self.adam.step()
            return
        grad = self.w.grad
        self.m.lerp_(grad, 0.1)
        self.v.lerp_((grad - self.m).square(), 0.08)
        snr = (self.m.square() / (self.v + 1e-10)).clamp_max(4)
        if self.j != 2:
            self.c.add_((1 - self.c - 2 * snr * self.c) / 65).clamp_(0.1, 1)
        self.w.addcdiv_(self.m, self.c * (self.v.sqrt() + 1e-5), value=-0.00046)
        signal = snr.mean(1)
        self.s.add_((signal * (1 - self.s) - 0.035 * self.s) / 28).clamp_(0, 1)
        if self.j == 1:
            self.wall = (
                self.wall + 1
                if ((signal > 0.24) & (self.c.mean(1) > 0.65)).any()
                else 0
            )
