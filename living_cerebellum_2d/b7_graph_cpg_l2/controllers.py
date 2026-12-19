from models import t, D, mv, reflex, features, Residual, anchor, cat

H, K = 6, 64


def shell(s, u):
    r = reflex(s)
    return (1 - r) * u - r * (0.45 * s[..., 0] + 0.5 * s[..., 1]).tanh()


class Causal:
    def __init__(self, net, s, grid):
        self.net = net
        self.base, self.high, self.sigma, self.delta, self.short = s.new_tensor(grid).T[
            :, :, None, None
        ]
        self.alpha = t.ones_like(s[..., 0])
        self.beta = t.zeros_like(self.alpha)
        self.mod = t.zeros_like(self.alpha)
        self.res = Residual(s, net, anchor["best"])
        self.freeze_last = t.zeros((), dtype=t.bool, device=D)
        self.eye = t.eye(s.size(-2), device=D)[:, None, None, :]

    def state(self):
        return self.alpha, self.beta, self.mod, self.res.b, self.res.W

    def predict(self, s, a, A):
        u = self.alpha[:, None] * a + self.beta[:, None]
        p, r = self.net(s, u, t.zeros_like(s), A[:, None])
        y = mv(self.res.W[:, None].mT, features(s, u, A[:, None]))
        return p + y[..., :8], (r + y[..., 8]).sigmoid()

    @t.no_grad()
    def update(self, s, a, A, z, i, freeze):
        u = self.alpha * a + self.beta
        du = self.delta * self.eye
        batch = t.cat([u[None], u + du, u - du])
        v = s.expand(len(batch), *s.shape)
        p, r = self.net(v, batch, t.zeros_like(v), A)
        plus, minus = p[1:].chunk(2)
        j = (plus - minus).diagonal(dim1=0, dim2=-2).mT / (2 * self.delta[..., None])
        x = features(s, u, A)
        y = mv(self.res.W.mT, x)
        e = z - (p[0] + y[..., :8])
        err = e.norm(dim=-1)
        hi, tau, rho = self.res.hp
        b = self.res.b if i else err
        m = (4 * (err / (b + 0.05) - tau)).sigmoid()
        # Optional kinematic and current projection excludes contact force.
        j[..., 6] *= 1 - self.short
        da = (j * e).sum(-1) / (0.001 + j.square().sum(-1))
        g = (self.base + (self.high - self.base) * m) * da / (1.01 + a.square())
        # Leave the component orthogonal to the local action tangent for W.
        rem = cat(
            e - j * da[..., None],
            ((reflex(z) >= 0.5).float() - (r[0] + y[..., 8]).sigmoid())[..., None],
        )
        w = (0.05 + (hi - 0.05) * m)[..., None] * x / (1 + x.square().sum(-1, True))
        k = -3 if freeze else None
        for dst, src in zip(
            self.state(),
            [
                (self.alpha + g * a).clamp(-1.5, 1.5),
                (self.beta + g).clamp(-0.5, 0.5),
                m,
                b + rho * (err - b),
                0.999 * self.res.W + w.unsqueeze(-1) * rem.unsqueeze(-2),
            ],
        ):
            src[-1].copy_(t.where(self.freeze_last, dst[-1], src[-1]))
            dst[:k].copy_(src[:k])
        return j.abs().amax() + g.abs().amax() + p.abs().amax()


def local_hp(s, grid, A):
    G = A + A.mT
    return (
        *s.new_tensor(grid).T[:3, :, None, None, None],
        [int(row[3]) for row in grid],
        G / G.sum(-1, True).clamp_min(1),
    )


def consensus(seq, score, elites):
    ids = score.topk(max(elites), 1, largest=False).indices
    picks = seq.gather(2, ids[None].expand_as(seq[:, :, : max(elites)]))
    if min(elites) == max(elites):
        return picks.mean(2)
    return t.stack([picks[:, i, :k].mean(1) for i, k in enumerate(elites)], 1)


@t.no_grad()
def local(s, A, predict, goal, prev, knots, lr, lu, hp, ledger):
    gamma, s1, s2, elite, G = hp
    mu = prev[None].expand(H, -1, -1, -1)
    peak = 0
    for sig, noise in zip((s1, s2), knots.chunk(2, 1)):
        v = s[:, None].expand(-1, noise.size(1), -1, -1, -1)
        score = 0
        actions = []
        for j in range(H):
            u = (
                mu[j, :, None] + sig * (noise[0] * (1 - j / 5) + noise[1] * (j / 5))
            ).clamp(-1, 1)
            u[:, 0] = mu[j]
            u[:, 1] = 0
            actions.append(u)
            v, r = predict(v, shell(v, u), A)
            peak = peak + v.abs().amax()
            score = (
                score
                + (v[..., 0] - goal[j, :, None]).square()
                + lr * r
                + lu * u.square()
            )
        ledger.append((v.size(1), len(actions)))
        score = score + gamma * (mv(G[:, None], score))
        peak = peak + score.abs().amax()
        mu = consensus(t.stack(actions), score, elite)
    return mu[0], peak
