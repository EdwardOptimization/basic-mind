from guard import *


class Cortex:
    def __init__(self, A, B, configs, interrupt):
        self.depth = matrices(tree(len(A)))[1].sum(1) - 1

        def tensor(x):
            return t.tensor(x, device=D, dtype=t.float32)

        self.window, self.scale = tensor(configs).T[:, :, None]
        self.enabled = tensor(interrupt)[:, None].bool()
        self.age = t.zeros(len(configs), B, device=D)
        self.best = self.age - 1e6
        self.step = self.scale.expand_as(self.age).clone()
        self.psi = tensor(INIT).expand(*self.age.shape, 4).clone()
        self.champ = self.psi.clone()
        self.offset = self.age.clone()
        self.g = t.ones(*self.age.shape, len(A), device=D)
        self.dx = self.age.clone()
        self.red = self.g * 0
        self.err = self.g * 0
        self.streak = self.g * 0
        self.std = tensor([0.22, 2.5, 0.65, 0.14])
        self.lo = tensor([0.1, 2.0, -3.14, -0.45])
        self.hi = tensor([1.35, 18.0, 3.14, 0.45])
        self.time = t.arange(1, 7, device=D)[:, None, None, None] * 0.02

    def state(self):
        return [self.psi, self.champ, self.g, self.red, self.err, self.streak] + [
            v[..., None] for v in (self.offset, self.step, self.age, self.dx, self.best)
        ]

    @t.no_grad()
    def target(self, i):
        a, w, h, c = self.psi.unbind(-1)
        return (
            self.g
            * a[..., None]
            * (
                (self.time + i * 0.02) * w[..., None]
                + self.offset[..., None]
                - h[..., None] * self.depth
            ).sin()
            + c[..., None]
        )

    @t.no_grad()
    def observe(self, i, dx, r, e, noise, frozen):
        # Only the summarizer sees tick data. Disabled arms retain uniform gates.
        active = t.ones_like(self.enabled)
        if frozen:
            active[-1] = False
        self.age += active
        self.dx += dx * active
        self.red += r * active[..., None]
        self.err += e * (active & self.enabled)[..., None]
        severe = (r.bool() | (e > 0.65)) & self.enabled[..., None]
        self.streak = t.where(
            active[..., None], (self.streak + 1) * severe, self.streak
        )
        alarm = (self.streak >= 6).any(-1) & (self.age >= 10) & active
        end = ((self.age >= self.window) | alarm) & active
        ticks = self.age.clamp_min(1)
        rate = self.red / ticks[..., None]
        err = self.err / ticks[..., None]
        self.search(
            i,
            end,
            alarm,
            self.dx / (0.02 * ticks),
            rate.mean(-1),
            rate * self.enabled[..., None],
            err,
            noise,
        )
        for x in [self.red, self.err, self.streak]:
            x.masked_fill_(end[..., None], 0)
        for x in [self.dx, self.age]:
            x.masked_fill_(end, 0)
        return alarm.float(), end.float()

    def search(self, i, end, alarm, v, red, rate, err, noise):
        score = v - 0.12 * red
        take = end & ((score > self.best) | alarm)
        self.champ = t.where(take[..., None], self.psi, self.champ)
        self.best = t.where(alarm, -1e6, t.where(take, score, self.best))
        size = t.where(
            alarm, self.scale * 1.7, t.where(take, self.step * 1.05, self.step * 0.78)
        )
        self.step = t.where(end, size.clamp(0.25, 1.8), self.step)
        bad = (rate > 0.25) | (err > 0.45)
        self.g = t.where(
            end[..., None] & self.enabled[..., None],
            t.where(bad, (self.g * 0.7).clamp_min(0.12), (self.g + 0.04).clamp_max(1)),
            self.g,
        )
        trial = (self.champ + self.step[..., None] * self.std * noise).clamp(
            self.lo, self.hi
        )
        new = t.where(end[..., None], trial, self.psi)
        self.offset = t.where(
            end,
            self.offset + (self.psi[..., 1] - new[..., 1]) * (i + 1) * 0.02,
            self.offset,
        )
        self.psi = new


INIT = [0.8, 12.0, 1.57, 0.0]
