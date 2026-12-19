from world_model_3d import *
from collections import deque


class SlotBank:
    def __init__(self, net, A, hp, write):
        self.net, self.A, self.write = net, A, write
        self.alpha, self.step = T(hp).split(1, -1)
        self.work = A.new_zeros(len(A), 4)
        self.bank = A.new_zeros(len(A), 5, 4)
        self.K = A.new_zeros(len(A), dtype=t.long)
        self.z = self.work
        self.active = self.K - 1
        self.axis = t.cat([t.eye(4, device=D), -t.eye(4, device=D)])
        self.history = deque(maxlen=20)
        self.recent = deque(maxlen=20)

    @t.no_grad()
    def observe(self, s, a, R, y):
        self.history.append((s, a, R, y))
        x, u, Q, p = [t.stack(v, 1) for v in zip(*self.history)]
        e = self.net.encode(x, u, p)
        w = self.work
        proposals = t.cat(
            [
                w[:, None],
                e[:, None],
                (w[:, None] + self.axis * self.step[..., None]).clamp(-1, 1),
                self.bank,
            ],
            1,
        )

        def window(x):
            return x[:, None, -8:]

        pred, _ = self.net(
            window(x),
            window(u),
            self.A[:, None, None],
            window(Q),
            proposals[:, :, None],
        )
        err = (pred - window(p))[..., :11].square().mean((-3, -2, -1))
        score, idx = err[:, :10].min(1)
        row = t.arange(len(w), device=D)
        self.work = t.lerp(w, proposals[row, idx], self.alpha)
        valid = t.arange(5, device=D) < self.K[:, None]
        best, j = err[:, 10:].masked_fill(~valid, 1e6).min(1)
        use = (best < 0.97 * err[:, 0]) & (best < 0.012)
        self.active = t.where(use, j, -1)
        self.z = t.where(use[:, None], self.bank[row, j], self.work)
        self.recent.append(t.cat([self.work, err[:, :1], best[:, None]], 1))
        h = t.stack(list(self.recent), 1)
        center = h[:, :, :4].mean(1)
        dist = (
            (self.bank - center[:, None]).norm(dim=-1).masked_fill(~valid, 10).amin(1)
        )
        stable = h[:, :, :4].var(1, unbiased=False).sum(1) < 0.05
        avg = h[:, :, 4:].mean(1)
        add = (
            self.write
            & (self.K < 5)
            & (len(self.recent) == 20)
            & stable
            & (dist > 0.42)
            & (avg[:, 0] < 0.009)
            & (avg[:, 1] > 1.09 * avg[:, 0])
        )
        self.bank.copy_(
            t.where(
                (add[:, None] & (t.arange(5, device=D) == self.K[:, None]))[..., None],
                center[:, None],
                self.bank,
            )
        )
        self.K = self.K + add.long()
        return t.cat(
            [
                self.work,
                self.z,
                self.K[:, None],
                self.active[:, None],
                self.bank.flatten(1),
                err,
            ],
            1,
        )


def shell(s, a):
    r = ((red(s) - 0.94) / 0.12).clamp(0, 1)
    r = r * r * (3 - 2 * r)
    return (1 - r) * a - r * (0.45 * s[..., 0] + 0.5 * s[..., 1]).tanh()


@t.no_grad()
def plan(net, s, R, A, z, prev, goal, noise):
    v, Q = s[:, None].expand(-1, 24, -1, -1), R[:, None].expand(-1, 24, -1, -1, -1)
    cost = 0
    for j, g in enumerate(goal):
        u = (prev[:, None] + 0.65 * t.lerp(noise[0], noise[1], j / 4)).clamp(-1, 1)
        u[:, 0] = prev
        u[:, 1] = 0
        if j == 0:
            first = u
        p, h = net(v, shell(v, u), A[:, None], Q, z[:, None])
        Q = advance(Q.expand(*p.shape[:-1], 3, 3), v, p)
        v = p.clamp(-6, 6)
        cost = cost + (v[..., 0] - g).square() + 0.22 * h.sigmoid() + 0.006 * u.square()
    G = A + A.mT
    cost = cost + 0.2 * ((G / G.sum(-1, True))[:, None] @ cost[..., None]).squeeze(-1)
    return first.gather(1, cost.topk(4, 1, largest=False).indices).mean(1), cost
