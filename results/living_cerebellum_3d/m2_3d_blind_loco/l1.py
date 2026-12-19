from soup_3d_m2 import *
import torch as t
from torch import nn
import torch.nn.functional as F

t.set_num_threads(1)
t.use_deterministic_algorithms(True)
t.backends.cuda.matmul.allow_tf32 = False
t.backends.cudnn.allow_tf32 = False
D = "cuda"
t.cuda.set_per_process_memory_fraction(
    1.9e9 / t.cuda.get_device_properties(0).total_memory
)
q = json.loads(checked("physics.json").read_text())["q"]


def T(x):
    return t.as_tensor(x, dtype=t.float32, device=D)


def ratio(s):
    return (
        t.maximum(
            t.maximum(s[..., 0].abs() / 1.04, s[..., 11] / 0.65),
            s[..., 12].abs() / 0.94,
        )
        / q
    )


def red(s):
    return (ratio(s) > 1).float()


def shell(s, a):
    r = ((ratio(s) - 0.94) / 0.12).clamp(0, 1)
    r = r * r * (3 - 2 * r)
    return (1 - r) * a - r * (0.45 * s[..., 0] + 0.5 * s[..., 1]).tanh()


def cat(*x):
    return t.cat(x, -1)


def norm(A):
    G = A + A.mT
    return G / G.sum(-1, True).clamp_min(1)


def features(s, a, A):
    return cat(s, a[..., None], t.ones_like(s[..., :1]), norm(A) @ s)


def edge(R):
    return (R.mT.unsqueeze(-3) @ R[..., None, :, :, :2]).flatten(-2)


def advance(R, s, p):
    # midpoint body angular velocity, Cayley rotation via quaternion
    x, y, z = ((s[..., 8:11] + p[..., 8:11]) * 0.05).unbind(-1)
    d = 2 / (1 + x * x + y * y + z * z)
    M = t.stack(
        [
            1 - d * (y * y + z * z),
            d * (x * y - z),
            d * (x * z + y),
            d * (x * y + z),
            1 - d * (x * x + z * z),
            d * (y * z - x),
            d * (x * z - y),
            d * (y * z + x),
            1 - d * (x * x + y * y),
        ],
        -1,
    )
    return R @ M.reshape(R.shape)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Net(nn.Module):
    def __init__(self, sym=True):
        super().__init__()
        self.sym = sym
        self.enc = nn.Linear(14, 32)
        self.msg = nn.ModuleList(nn.Linear(32, 64) for _ in range(2 if sym else 0))
        self.blocks = nn.ModuleList(
            mlp(88, 48, 32) if sym else mlp(96, 62, 32) for _ in range(2)
        )
        self.head = mlp(32, 32, 14)

    def forward(self, s, a, A, R):
        h = F.silu(self.enc(cat(s, a[..., None])))
        if self.sym:
            W = norm(A)
            E = edge(R)
            M = (
                cat(W[..., None].expand_as(E[..., :1]), W[..., None] * E)
                .transpose(-1, -3)
                .transpose(-1, -2)
                .contiguous()
            )
        for i, b in enumerate(self.blocks):
            if self.sym:
                g, v = self.msg[i](h).tanh().split([8, 56], -1)
                v = v.unflatten(-1, (7, 8)).transpose(-2, -3)
                m = ((M @ v).transpose(-2, -3) * (1 + g.unsqueeze(-2))).flatten(-2)
            else:
                m = cat(A @ h, A.mT @ h)
            h = h + b(cat(h, m))
        y = self.head(h)
        return s + y[..., :13], y[..., 13]


def mv(W, x):
    return (W @ x[..., None]).squeeze(-1)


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
        k = freeze
        for dst, src in zip(
            self.state(),
            [
                (self.alpha + g * a).clamp(-1.5, 1.5),
                (self.beta + g).clamp(-0.5, 0.5),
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
