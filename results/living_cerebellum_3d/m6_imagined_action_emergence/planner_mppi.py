import os

os.environ.update(
    CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_CACHE_DISABLE="1", TMPDIR=os.getcwd()
)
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
q = 1.1162607669830322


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


class RLS:
    def __init__(self, s, hp):
        self.lam, beta = hp
        self.P = t.eye(28, device=D).expand(*s.shape[:-1], 28, 28) * beta
        self.W = s.new_zeros(*s.shape[:-1], 14, 28)

    def pred(self, s, a, A):
        y = mv(self.W[:, None], features(s, a, A))
        return s + y[..., :13], y[..., 13]

    def update(self, s, a, A, p):
        x = features(s, a, A)
        y = cat(p - s, red(p)[..., None]) - mv(self.W, x)
        k = mv(self.P, x)
        g = k / (self.lam + (x * k).sum(-1, True))
        self.P = (self.P - g[..., None] * k[..., None, :]) / self.lam
        self.P = (self.P + self.P.mT) * 0.5
        self.W += y[..., None] * g[..., None, :]


H = 12
C = 24
K = 4


@t.no_grad()
def plan(model, s, R, A, direction, prev, mean, noise, linear, random_only, horizon):
    # [batch, samples, time, joints]
    b, c, k, n = noise.shape
    delta = (
        F.interpolate(
            noise.transpose(-1, -2).reshape(b * c, n, k),
            size=H,
            mode="linear",
            align_corners=True,
        )
        .reshape(b, c, n, H)
        .transpose(-1, -2)
    )
    paths = (mean[:, None] + 0.52 * delta).clamp(-0.78, 0.78)
    if random_only:
        return paths[:, 0]
    s = s[:, None].expand(b, c, n, 13)
    R = R[:, None].expand(b, c, n, 3, 3)
    last = prev[:, None]
    cost = 0.0
    for i in range(horizon):
        a = shell(s, paths[:, :, i])
        if linear:
            p, r = model.pred(s, a, A)
            r = r.clamp(0, 1)
        else:
            p, r = model.pred(s, a, A, R)
        p = p.clamp(-4, 4)
        R = advance(R, s, p)
        v = mv(R, p[..., 5:8] * 2).mean(-2)
        progress = (direction[:, None] * v).sum(-1)
        tilt = 1 - R[..., 2, 2].mean(-1)
        penalty = (
            0.14 * r
            + 0.21 * p[..., 0].square()
            + 0.025 * a.square()
            + 0.055 * (a - last).square()
        )
        cost = cost + 0.94**i * (-progress + 0.08 * tilt + penalty.mean(-1))
        s, last = p, a
    weights = (-cost / (0.006 * horizon)).softmax(1)
    return (paths * weights[:, :, None, None]).sum(1)
