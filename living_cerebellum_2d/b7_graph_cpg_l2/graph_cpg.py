import torch as t
from math import pi


class Graph:
    @t.no_grad()
    def __init__(self, G, cfg, orientation=None):
        self.G = G
        self.orientation = orientation
        self.k, self.w, a, self.std, self.pen, self.safe, self.stall, self.pain = cfg
        z = G[..., 0] * 0
        self.phase = z.clone()
        self.c = z.clone()
        self.a = z + a
        self.psi = G * 0
        self.best_a = self.a.clone()
        self.best_p = self.psi.clone()
        self.value = z[:, :1] - 1e6
        self.scale = z[:, :1] + 1
        self.bad = z.bool()
        self.last = z[:, :1].clone()

    def state(self):
        return (
            self.a,
            self.psi,
            self.c,
            self.best_a,
            self.best_p,
            self.value,
            self.scale,
            self.bad.float(),
            self.last,
        )

    def target(self):
        x = self.phase
        out = []
        for j in range(6):
            delta = x[:, None, :] - x[:, :, None] - self.psi
            x = x + 0.02 * (self.w + self.k * (self.G * delta.sin()).sum(-1))
            if j == 0:
                self.phase = x
            out.append(self.a * x.sin() + self.c)
        return t.stack(out)

    def adapt(self, v, r, motion, noise):
        # m/s, per-node time averages. No lesion label.
        u = v - self.pen * (r.mean(-1, True) - self.safe).relu().square()
        flag = (motion < self.stall) | (r > self.pain)
        bad = self.bad & flag
        self.bad = flag
        shock = (v < self.last - 0.07) & (v < 0)
        self.last = v
        win = u > self.value
        self.best_a = t.where(win, self.a, self.best_a)
        self.best_p = t.where(win[..., None], self.psi, self.best_p)
        self.value = t.where(win, u, self.value * 0.94)
        self.scale = (self.scale * t.where(win, 1.12, 0.84)).clamp(0.12, 1.25)
        s = self.std * self.scale
        e, b = noise
        near = bad[:, :, None] | bad[:, None, :]
        if self.orientation is None:
            # unordered iid edge variables via skew projection
            d = (e - e.mT) * 0.70710678 * self.G
            h = b
            amp = bad.float()
            local = near
        else:
            d = e[:, :1, :1] * self.orientation
            h = b[:, :1]
            amp = bad.float().mean(-1, True)
            local = near.flatten(1).any(1)[:, None, None]
        explore = local | (shock[..., None] & ~bad.any(-1, True)[..., None])
        self.psi = (
            self.best_p
            + d * t.where(explore, s[..., None].clamp_min(0.85), s[..., None])
        ).clamp(-pi, pi)
        self.best_a = (self.best_a * (1 - 0.35 * amp)).clamp(0.05, 1.35)
        self.a = (self.best_a + 0.20 * s * h * (1 - amp)).clamp(0.05, 1.35)
