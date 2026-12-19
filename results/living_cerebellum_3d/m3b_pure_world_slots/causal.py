from soup_3d_m3b import *


def mask(x):
    y = x.clone()
    y[..., 12] = 0
    return y


class Causal:
    def __init__(self, s, net):
        self.net = net
        self.alpha = t.ones_like(s[..., 0])
        self.beta = t.zeros_like(self.alpha)
        self.b = t.zeros_like(self.alpha)
        self.W = s.new_zeros(*self.b.shape, 14, 28)

    def state(self):
        return self.alpha, self.beta, self.b, self.W

    def pred(self, s, a, A, R):
        u = a * self.alpha[:, None] + self.beta[:, None]
        s = mask(s)
        p, l = self.net(s, u, A, R)
        y = mv(self.W[:, None], features(s, u, A))
        return mask(p + y[..., :13]), (l + y[..., 13]).sigmoid()

    @t.no_grad()
    def update(self, s, a, A, R, z, i, freeze):
        s, z = mask(s), mask(z)
        u = a * self.alpha + self.beta
        n = u.size(-1)
        du = 0.08 * t.eye(n, device=D)
        aa = t.cat([u[None], u + du[:, None], u - du[:, None]])
        p, l = self.net(s.expand(*aa.shape, 13), aa, A, R)
        plus, minus = p[1:].chunk(2)
        J = (plus - minus).diagonal(dim1=0, dim2=-2).mT / 0.16
        J[..., 11:] = 0
        x = features(s, u, A)
        y = mv(self.W, x)
        e = z - p[0] - y[..., :13]
        e[..., 11:] = 0
        err = e.norm(dim=-1)
        b = self.b if i else err
        m = (4 * (err / (b + 0.05) - 1.6)).sigmoid()
        da = (J * e).sum(-1) / (0.001 + J.square().sum(-1))
        g = (0.085 + 0.5 * m) * da / (1.01 + a.square())
        rem = cat(e - 0.55 * J * da[..., None], t.zeros_like(e[..., :1]))
        w = (0.38 + 0.42 * m)[..., None] * x / (1 + x.square().sum(-1, True))
        k = freeze
        for dst, src in zip(
            self.state(),
            [
                (self.alpha + g * a).clamp(-1.5, 1.5),
                (0.92 * self.beta + 0.2 * g).clamp(-0.5, 0.5),
                b + 0.08 * (err - b),
                0.999 * self.W + rem[..., None] * w[..., None, :],
            ],
        ):
            dst[:k].copy_(src[:k])


@t.no_grad()
def plan(s, A, R, prev, goal, noise, c):
    G = norm(A)[:, None]
    mu = prev[None].expand(6, -1, -1)
    peak = 0
    for sigma, eps in zip([0.7, 0.28], noise):
        v = s[:, None].expand(-1, 32, -1, -1)
        Q = R[:, None].expand(-1, 32, -1, -1, -1)
        cost = 0
        seq = []
        for j in range(6):
            u = (mu[j, :, None] + sigma * t.lerp(eps[0], eps[1], j / 5)).clamp(-1, 1)
            u[:, 0] = mu[j]
            u[:, 1] = 0
            seq.append(u)
            a = shell(v, u)
            z, h = c.pred(v[:], a[:], A[:, None], Q)
            Q = advance(Q, v[:], z)
            v = z.clamp(-6, 6)
            risk = h
            cost = (
                cost
                + (v[..., 0] - goal[j, :, None]).square()
                + 0.22 * risk
                + 0.006 * u.square()
            )
            peak = peak + z.abs().amax() + h.abs().amax()
        cost += 0.2 * mv(G, cost)
        idx = cost.topk(5, 1, largest=False).indices
        mu = t.stack(seq).gather(2, idx[None].expand(6, -1, -1, -1)).mean(2)
    return mu[0], peak + cost.abs().amax()
