from controllers import t, D, cat, mv
import numpy as np
from math import pi


def signs(world, B):
    return np.random.default_rng(world + 912345).permutation([-1, 1] * (B // 2))


class SymCortex:
    @t.no_grad()
    def __init__(self, A, sg, configs):
        self.depth = t.zeros_like(A[..., 0])
        for _ in range(A.size(-1) - 1):
            self.depth = mv(A, self.depth + 1)
        z = self.depth[..., 0] * 0
        a, w, h, ridge, self.cur, self.pen, self.safe = z.new_tensor(configs).T[
            :, :, None
        ]
        self.psi = t.stack([a + z, w + z, h * z.new_tensor(sg), z], -1)
        self.offset = z.clone()
        self.dx = z.clone()
        self.red = z.clone()
        self.P = t.eye(6, device=D).expand(*z.shape, 6, 6) / ridge[..., None, None]
        self.W = z.new_zeros(*z.shape, 6, 2)
        self.time = t.arange(1, 7, device=D)[:, None, None, None] * 0.02
        self.peak = z.new_zeros(())

    def state(self):
        return self.psi, self.offset, self.dx, self.red, self.P, self.W

    def target(self, i):
        a, w, h, c = [v[..., None] for v in self.psi.unbind(-1)]
        return (
            a
            * (
                (self.time + i * 0.02) * w + self.offset[..., None] - h * self.depth
            ).sin()
            + c
        )

    @staticmethod
    def phi(p):
        a, w, h, _ = p.unbind(-1)
        q = (a / 1.25) * (w / 18)
        return t.stack(
            [
                t.ones_like(q),
                q * h.sin(),
                q * h.cos(),
                q * (2 * h).sin(),
                q * (2 * h).cos(),
                q,
            ],
            -1,
        )

    @staticmethod
    def candidates(u):
        p = u * u.new_tensor([0.85, 10, pi, 0.4]) + u.new_tensor([0.4, 8, 0, -0.2])
        p[:, 0, 2] = 0
        p[:, 1, 2] = pi
        return t.cat([p, p * p.new_tensor([1, 1, -1, 1])], 1)

    @t.no_grad()
    def observe(self, i, dx, red, u, sg, frozen):
        k = slice(None, -3 if frozen else None)
        self.dx[k] += dx[k]
        self.red[k] += red[k].mean(-1)
        if (i + 1) % 50:
            return
        x = self.phi(self.psi[k])
        y = t.stack([self.dx[k], self.red[k] / 50], -1)
        px = mv(self.P[k], x)
        gain = px / (1 + (x * px).sum(-1, True))
        self.W[k] += gain[..., None] * (y - mv(self.W[k].mT, x))[..., None, :]
        self.P[k] -= gain[..., None] * px[..., None, :]
        self.P[k] = (self.P[k] + self.P[k].mT) * 0.5
        if i == 49:
            self.psi[k, ..., 2] *= -1
        elif i < 599:
            p = self.candidates(u)
            p[..., 2] *= p.new_tensor(sg)[:, None]
            X = self.phi(p)
            v, r = (X @ self.W[k]).unbind(-1)
            sigma = ((X @ self.P[k]) * X).sum(-1).clamp_min(0).sqrt()
            score = (
                v
                + self.cur[k, ..., None] * sigma
                - self.pen[k, ..., None] * (r - self.safe[k, ..., None]).relu().square()
            )
            self.peak = score.abs().amax()
            new = p[t.arange(len(sg), device=D), score.argmax(-1)]
            self.offset[k] += (self.psi[k, ..., 1] - new[..., 1]) * (i + 1) * 0.02
            self.psi[k] = new
        self.dx[k] = 0
        self.red[k] = 0
