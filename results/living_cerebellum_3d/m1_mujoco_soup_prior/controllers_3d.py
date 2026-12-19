from models_3d import *

arms = [
    "NoReflex-PD",
    "Pure-Reflex-PD",
    "Online-RLS-MPC",
    "SymNorm3D-NoZ-MPC",
    "SymNorm3D-Causal",
    "Frozen-Causal",
]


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
        p, l = self.net(s, u, A, R)
        y = mv(self.W[:, None], features(s, u, A))
        return p + y[..., :13], (l + y[..., 13]).sigmoid()

    def update(self, s, a, A, R, z, i, freeze):
        u = a * self.alpha + self.beta
        n = u.size(-1)
        du = 0.08 * t.eye(n, device=D)
        aa = t.cat([u[None], u + du[:, None], u - du[:, None]])
        p, l = self.net(s.expand(*aa.shape, 13), aa, A, R)
        plus, minus = p[1:].chunk(2)
        J = (plus - minus).diagonal(dim1=0, dim2=-2).mT / 0.16
        J[..., 11] = 0
        x = features(s, u, A)
        y = mv(self.W, x)
        e = z - p[0] - y[..., :13]
        err = e.norm(dim=-1)
        b = self.b if i else err
        m = (4 * (err / (b + 0.05) - 1.6)).sigmoid()
        da = (J * e).sum(-1) / (0.001 + J.square().sum(-1))
        g = (0.18 + 0.7 * m) * da / (1.01 + a.square())
        rem = cat(
            e - J * da[..., None], (red(z) - (l[0] + y[..., 13]).sigmoid())[..., None]
        )
        w = (0.05 + 0.35 * m)[..., None] * x / (1 + x.square().sum(-1, True))
        k = -16 if freeze else None
        for dst, src in zip(
            self.state(),
            [
                (self.alpha + g * a).clamp(-1.5, 1.5),
                (self.beta + g).clamp(-0.5, 0.5),
                b + 0.08 * (err - b),
                0.999 * self.W + rem[..., None] * w[..., None, :],
            ],
        ):
            dst[16:k].copy_(src[16:k])


@t.no_grad()
def plan(s, A, R, prev, goal, noise, r, c):
    B = 16
    G = norm(A)[:, None]
    mu = prev[None].expand(6, -1, -1)
    peak = 0
    for sigma, eps in zip([0.7, 0.28], noise):
        v = s[:, None].expand(-1, 32, -1, -1)
        Q = R[B:, None].expand(-1, 32, -1, -1, -1)
        cost = 0
        seq = []
        for j in range(6):
            u = (mu[j, :, None] + sigma * t.lerp(eps[0], eps[1], j / 5)).clamp(-1, 1)
            u[:, 0] = mu[j]
            u[:, 1] = 0
            seq.append(u)
            a = shell(v, u)
            p, l = r.pred(v[:B], a[:B], A[:B, None])
            z, h = c.pred(v[B:], a[B:], A[B:, None], Q)
            Q = advance(Q, v[B:], z)
            v = t.cat([p, z]).clamp(-6, 6)
            risk = t.cat([l.clamp(0, 1), h])
            cost = (
                cost
                + (v[..., 0] - goal[j, :, None]).square()
                + 0.22 * risk
                + 0.006 * u.square()
            )
            peak = peak + p.abs().amax() + z.abs().amax() + l.abs().amax()
        cost += 0.2 * mv(G, cost)
        idx = cost.topk(5, 1, largest=False).indices
        mu = t.stack(seq).gather(2, idx[None].expand(6, -1, -1, -1)).mean(2)
    finite(peak, cost)
    return mu[0]


def bytesof(xs):
    return b"".join(x.contiguous().cpu().numpy().tobytes() for x in xs)


@t.no_grad()
def closed(name, seed, net, flip, path):
    B = 16
    count = 6 if flip else 5
    bodies = [Body(name, seed, 3, i) for j in range(count) for i in range(B)]
    A = T(np.stack([b.A for b in bodies]))
    n = A.size(-1)
    rng = np.random.default_rng([seed, 4, zoo.index(name)])
    phase = T(rng.uniform(-np.pi, np.pi, (B, n)))
    goal = 0.86 * t.sin(T(np.arange(205))[:, None, None] * 0.115 + phase)
    hit = rng.integers(n, size=B)
    sign = np.ones((B, n), "f")
    sign[np.arange(B), hit] = -1
    gen = t.Generator(device=D).manual_seed(seed * 100 + n)

    def obs(data):
        return [T(np.stack(x)) for x in zip(*data)]

    s, R = obs([b.obs() for b in bodies])
    r = RLS(s[32:48], hp)
    c = Causal(s[48:], net)
    prev = t.zeros_like(s[32:, :, 0])
    trace = []
    history = []
    for i in range(200):
        pd = (
            (
                2.3 * (goal[i] - s[:32, :, 0].reshape(2, B, n))
                - 0.62 * s[:32, :, 1].reshape(2, B, n)
            )
            .clamp(-1, 1)
            .flatten(0, 1)
        )
        noise = t.randn(2, 2, B, 32, n, generator=gen, device=D).repeat(
            1, 1, count - 2, 1, 1
        )
        prev = plan(
            s[32:],
            A[32:],
            R[32:],
            prev,
            goal[i : i + 6].repeat(1, count - 2, 1),
            noise,
            r,
            c,
        )
        cmd = t.cat([pd, prev])
        a = t.cat([pd[:B], shell(s[B:], cmd[B:])])
        motor = a.cpu().numpy().copy()
        if flip and i >= 100:
            motor *= np.tile(sign, (count, 1))
        z, Q = obs([b.step(u) for b, u in zip(bodies, motor)])
        r.update(s[32:48], a[32:48], A[32:48], z[32:48])
        c.update(s[48:], a[48:], A[48:], R[48:], z[48:], i, flip and i >= 100)
        finite(z, a, *c.state(), r.W, r.P)
        trace.append(
            cat(
                s,
                z,
                cmd[..., None],
                a[..., None],
                T(motor)[..., None],
                goal[i].repeat(count, 1)[..., None],
                t.cat([t.ones_like(a[:48]), c.alpha])[..., None],
            ).reshape(count, B, n, -1)
        )
        if flip:
            history.append(t.cat([x[B:].reshape(2, B, n, -1) for x in c.state()], -1))
        s, R = z, Q
    tr = t.stack(trace).cpu().numpy()
    if flip:
        h = t.stack(history).cpu().numpy()
        assert tr[:100, 4].tobytes() == tr[:100, 5].tobytes()
        assert h[:100, 0].tobytes() == h[:100, 1].tobytes() and all(
            x.tobytes() == h[99, 1].tobytes() for x in h[100:, 1]
        )
        np.savez_compressed(path + "-state", state=h)
    np.savez(path, trace=tr, hit=hit)
