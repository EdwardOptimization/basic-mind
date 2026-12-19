from soup_step import SoupEnv, D, t, Path, json
from guard import *
import numpy as np
from claimer import orient

B = 24


class BlindBodyWrapper:
    @t.no_grad()
    def __init__(self, world, n, count, signed=False, fault="", duration=240):
        self.env = SoupEnv(world, n, B, 900 if fault else duration + 150, fault, count)
        self.n = n
        rng = np.random.default_rng(world + 500000)
        perm = lambda: t.tensor(
            np.stack([rng.permutation(n) for _ in range(B)]), device=D
        )
        self.obs = perm()  # sensor -> physical
        self.motor = perm()  # motor -> physical
        self.p = self.motor.argsort(1).gather(1, self.obs)
        self.sign = t.ones(B, n, device=D)
        if signed:
            self.sign = (
                1
                - 2
                * (
                    perm() < (n // 2 + (n % 2) * (t.arange(B, device=D)[:, None] % 2))
                ).float()
            )
        self.graph = self.env.A[self.obs[:, :, None], self.obs[:, None, :]]
        self.random = perm()
        self.tree = t.tensor(
            np.stack(
                [
                    orient(rng.random((n, n)).astype("f"), rng.integers(n))
                    for _ in range(B)
                ]
            ),
            device=D,
        )
        self.count = count
        self.steps = 0

    def sense(self):
        return self.env.s.view(self.count, B, self.n, 8).gather(
            2, self.obs[None, :, :, None].expand(self.count, B, -1, 8)
        )

    @t.no_grad()
    def send(self, wires):
        physical = (wires.gather(2, self.p[None].expand_as(wires)) * self.sign).gather(
            2, self.obs.argsort(1)[None].expand_as(wires)
        )
        self.env.step(physical.flatten(0, 1))
        self.steps += 1
        return self.sense()

    @t.no_grad()
    def start(self, u):
        states = [self.sense()]
        for a in u:
            states.append(self.send(a.expand(self.count, -1, -1)))
        x = t.stack(states)
        assert self.steps == 150 and t.equal(x, x[:, :1].expand_as(x))
        return x[:, 0].contiguous()


def scores(p, s, a, body):
    g = body.graph
    return t.stack(
        [
            (p == body.p).float().mean(1),
            (s == body.sign).float().mean(1),
            (a * (g + g.mT)).sum((1, 2)) / (body.n - 1),
            (a * g).sum((1, 2)) / (body.n - 1),
            (a.sum(2).argmin(1) == g.sum(2).argmin(1)).float(),
        ],
        1,
    )
