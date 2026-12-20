import numpy as np
import torch as t
from envs_3d import cost, score

import dna, os

ARMS = ["G2-MetaDNA", "G2-RandomDNA", "Hand-TrueECM", "Hand-AdamW", "Static-RMA"]
MODES = range(5)
ADAM, RATE, RECRUIT, REST = 0.0003, 0.0004, 0.009, 0.28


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


class Cell:
    def __init__(self, d, n, l, mode):
        self.mode = mode
        h = 32
        m = 3
        self.m = m
        self.d = d
        self.n = n
        i = d + n + l + (d if mode == 4 else 0)

        def w(*shape, scale=1):
            return t.nn.Parameter(t.randn(*shape) * scale / shape[-2] ** 0.5)

        self.p = [
            w(m, d + n + 1, h),
            w(m, h, d, scale=0.025),
            w(i + 1, h),
            w(h, n, scale=0.07),
            w(i + 1, h),
            w(h, 1, scale=0.05),
        ]
        self.arr = [z.detach().numpy() for z in self.p]
        self.opt = t.optim.AdamW(self.p, lr=ADAM) if mode == 3 else None
        self.mom, self.v, self.maturity = [
            [t.full_like(z, f) for z in self.p] for f in [0.0, 0.0, 0.25]
        ]
        self.hard = 0.25
        self.snr = 0.0
        if mode < 2:
            self.psi = t.load(
                ["raw/evolved_dna.pt", "raw/random_dna.pt"][mode], weights_only=True
            )[None]
            self.h = t.zeros(1, sum(z.numel() for z in self.p), 3)
        self.buf = np.empty((320, 2 * d + 2 * n + l + d), np.float32)
        self.count = 0
        self.steps = 0
        self.err = None
        self.direction = np.zeros((n + 1, n))
        self.energy = self.press = 0.0

    def predict(self, x, u):
        a, b = self.arr[:2]
        return (np.tanh(np.concatenate((x, u, [1.0])) @ a)[:, None, :] @ b)[:, 0].mean(
            0
        )

    def act(self, x, g, u, latent):
        a, b = self.arr[2:4]
        parts = [x, u, g]
        if self.mode == 4:
            parts.append(latent)
        return np.tanh(np.tanh(np.concatenate(parts + [[1.0]]) @ a) @ b)

    def train(self, r):
        self.steps += 1
        for z in self.p:
            z.grad = None
        x, u, a, y, g, l = t.from_numpy(
            self.buf[r.integers(min(self.count, 320), size=32)]
        ).split(
            [
                self.d,
                self.n,
                self.n,
                self.d,
                self.buf.shape[1] - 3 * self.d - 2 * self.n,
                self.d,
            ],
            1,
        )
        one = t.ones_like(x[:, :1])
        A, B, C, D, F, G = self.p

        def pred(x, u, A, B):
            return t.bmm(t.tanh(t.cat([x, u, one], 1) @ A), B)

        def net(x, u, W, V):
            inputs = [x, u, g]
            if self.mode == 4:
                inputs.append(l)
            return t.tanh(t.cat(inputs + [one], 1) @ W) @ V

        def val(x, u):
            return net(x, u, F, G).flatten()

        def pol(x, u):
            return net(x, u, C, D).tanh()

        delta = pred(x, u, A, B)
        mask = t.rand(self.m, 32) < 0.75
        loss = (((delta - (y - x)) ** 2).mean(2) * mask).mean()
        with t.no_grad():
            target = cost(y, g) + 0.94 * val(y, a)
        td = target - val(x, u)
        loss = loss + 0.05 * td.square().mean()
        if self.m == 3:
            for j in range(6):
                a = pol(x, u)
                heads = pred(x, u, A.detach(), B.detach())
                x = x + heads.mean(0)
                u = a
                loss = (
                    loss
                    + 0.94**j
                    * (
                        cost(x, g)
                        + 0.095 * a.square().mean(1)
                        + (
                            0
                            if self.m == 1
                            else 180 * heads.var(0, unbiased=False).mean(1)
                        )
                    ).mean()
                )
            loss = loss + 0.94**6 * net(x, u, F.detach(), G.detach()).mean()
        loss.backward()
        with t.no_grad():
            # Common recruitment/sleep clock, independent of optimizer state.
            self.hard = 1 - 0.75 * np.exp(-self.steps / 220)
            if self.opt:
                self.opt.step()
            elif self.mode < 2:
                vec = t.nn.utils.parameters_to_vector
                w, h = dna.step(
                    self.psi,
                    vec(self.p)[None],
                    vec([z.grad for z in self.p])[None],
                    self.h,
                    t.tensor([[np.tanh(1000 * self.err)]], dtype=t.float32),
                    RATE,
                )
                self.h = h
                for z, v in zip(self.p, w[0].split([z.numel() for z in self.p])):
                    z.copy_(v.view_as(z))
            else:
                sn = []
                for i, (z, m, v, c) in enumerate(
                    zip(self.p, self.mom, self.v, self.maturity)
                ):
                    sn.append(
                        ecm(z, z.grad, m, v, c, 0.00055 if i < 2 else 0.00006).mean()
                    )
                self.snr = t.stack(sn).mean().item()
                if self.mode == 4:
                    self.hard = t.stack([c.mean() for c in self.maturity]).mean().item()
            for z in self.p:
                z.grad = None


class Mind:
    def __init__(self, d, n, l, mode, seed):
        t.manual_seed(seed)
        self.r = np.random.default_rng(seed + 93)
        self.cells = [Cell(d, n, l, mode) for _ in range(1 if mode == 4 else 8)]
        self.mode = mode
        self.lat = np.zeros(d)
        self.u = np.zeros(n)
        self.s = np.zeros(8)
        self.s[0] = 1
        self.k = 0
        self.frozen = False
        self.risk = 0.5
        self.tick = 0
        self.priority = self.r.permutation(np.arange(1, 8))

    def act(self, x, g):
        a = self.cells[self.k].act(x, g, self.u, self.lat)
        return np.clip(a + self.noise, -1, 1)

    def prepare(self, x, g):
        self.risk += 0.06 * (score(x, g) - self.risk)
        c = self.cells[self.k]
        self.sleep = (
            self.frozen
            or (self.risk < 1e-6 and (c.err or 0) < 1e-8)
            or (
                c.hard > 0.54
                and c.err is not None
                and c.err < 0.00065
                and self.risk < REST
            )
        )
        self.noise = (
            0
            if self.sleep
            else self.r.normal(0, 0.19 * np.tanh(3 * self.risk), len(self.u))
        )

    def observe(self, x, g, a, y):
        win = self.cells[self.k]
        active = [i for i in range(len(self.cells)) if self.s[i] >= 0.5]
        for i in active:
            c = self.cells[i]
            residual = y - x - c.predict(x, self.u)
            err = residual @ residual / len(x)
            c.err = err if c.err is None else 0.67 * c.err + 0.33 * err
            n = len(a)
            z = np.outer(np.append(self.u, 1.0), residual[len(g) + n : len(g) + 2 * n])
            c.direction += 0.055 * (z - c.direction)
            c.energy += 0.055 * ((z * z).sum() - c.energy)
            sn = (c.direction**2).sum() / (c.energy + 1e-8)
            c.press += 0.1 * (
                np.tanh(max(0, sn - 0.105) * 9)
                * np.tanh(max(0, c.err - 0.00016) * 4000)
                - c.press
            )
        updated = False
        if not self.frozen:
            win.buf[win.count % 320] = np.concatenate((x, self.u, a, y, g, self.lat))
            win.count += 1
            if not self.sleep:
                self.tick += 1
                if self.tick % 6 == 0:
                    win.train(self.r)
                    updated = True
            if len(self.cells) > 1 and len(active) < 8:
                j = next(j for j in self.priority if self.s[j] < 0.5)
                self.s[j] += (
                    RECRUIT * win.press if win.hard > 0.54 else 0
                ) - 0.009 * self.s[j]
                if self.s[j] >= 0.5:
                    self.cells[j].err = win.err
                    active.append(j)
        self.lat = 0.8 * self.lat + 0.2 * (y - x)
        self.u = a
        self.k = min(active, key=lambda i: self.cells[i].err)
        return updated
