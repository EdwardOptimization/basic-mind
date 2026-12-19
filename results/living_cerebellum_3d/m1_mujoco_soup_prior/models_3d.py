from soup_3d import *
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
q = json.loads(Path("physics.json").read_text())["q"]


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


def batch(args):
    b = list(map(twitch, args))
    return [T(np.stack(v)) for v in zip(*b)]


@t.no_grad()
def tune():
    data = [batch([(name, j, 0, i) for j in (1, 2) for i in range(8)]) for name in tiny]
    scores = []
    for lam in (0.98, 1.0):
        for beta in (0.1, 1.0, 10.0):
            err = 0
            for s, R, a, A, _ in data:
                r = RLS(s[:, 0], (lam, beta))
                for i in range(200):
                    p, l = r.pred(s[:, i : i + 1], a[:, i : i + 1], A[:, None])
                    z = s[:, i + 1]
                    err += ((p[:, 0] - z) ** 2).mean() + 0.1 * (
                        (l[:, 0] - red(z)) ** 2
                    ).mean()
                    r.update(s[:, i], a[:, i], A, z)
            scores.append([float(err / 600), lam, beta])
    print(scores)
    Path("dev.json").write_text(json.dumps(sorted(scores)))


if __name__ == "__main__":
    for k in [True, False]:
        net = Net(k).to(D)
        print(sum(p.numel() for p in net.parameters()))
        s, R, a, A, _ = batch([("Snake3", 1, 0, 0)])
        print(net(s[:, 0], a[:, 0], A, R[:, 0])[0].shape)
    tune()
hp = json.loads(Path("dev.json").read_text())[0][1:]


def finite(*xs):
    for x in xs:
        assert t.isfinite(x).all()


def guard():
    def fail(*a, **k):
        raise RuntimeError("forbidden deployment gradient")

    t.Tensor.backward = t.autograd.backward = t.autograd.grad = fail
    assert not t.is_grad_enabled()
