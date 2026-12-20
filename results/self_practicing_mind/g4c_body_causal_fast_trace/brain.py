import torch
from torch import nn

ARMS = [
    "G4c-FullCausal",
    "G4c-JointOnly",
    "G4c-NoFastTrace",
    "G4c-RandomBrain",
    "Passive",
]
FILES = [
    "raw/" + k + ".pt"
    for k in ["full_causal", "joint_only", "no_fast_trace", "random_brain"]
]


def mlp(n, h, k):
    return nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, k))


class Trace(nn.Module):
    def __init__(self):
        super().__init__()
        self.sensor = nn.Linear(3, 4)
        self.drive = nn.Parameter(torch.randn(4))
        self.decay = nn.Parameter(torch.tensor([2.0, 3.0, 3.5, 4.0]))
        self.read = nn.Sequential(
            nn.Linear(4, 8, bias=False), nn.Tanh(), nn.Linear(8, 1, bias=False)
        )

    def forward(self, x, u, f):
        z = (
            self.sensor(x).tanh().unsqueeze(-2)
            * (u[..., None, :, None] * self.drive).tanh()
        )
        decay = self.decay.sigmoid()
        if z.ndim == 5:
            states = []
            for a in z.unbind():
                f = f * decay + a
                states.append(f)
            f = torch.stack(states)
        else:
            f = f * decay + z
        return f, self.read(f).squeeze(-1)


class Brain(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.fast = i != 2
        self.body = i in (0, 3)
        if self.fast:
            self.j = Trace()
            self.base = nn.Linear(2, 1)
        self.port = mlp(
            14 + 1 + (5 if self.fast else 2) + (6 if self.body else 0), 32, 1
        )
        self.value = mlp(16, 48, 1)
        if self.body:
            self.b = Trace()
            self.bg = mlp(14, 32, 6)
            self.cmd = mlp(14, 24, 6)
        with torch.no_grad():
            for mod in [self.port, self.cmd] if self.body else [self.port]:
                mod[-1].weight.mul_(0.15)
                mod[-1].bias.zero_()

    def init(self, b, n):
        return (
            torch.zeros(b, n + 6 * self.body, n, 4) if self.fast else torch.zeros(b, 1)
        )

    def traces(self, x, g, d, f):
        n = x.size(-2)
        u = x[..., 3]
        a, h = self.j(x[..., :3], u, f[..., :n, :, :])
        p = self.base(x[..., :2]).squeeze(-1) + (h @ x[..., 4, None]).squeeze(-1)
        b = q = None
        if self.body:
            y = torch.stack([d, d.abs(), d.tanh()], -1)
            c, b = self.b(y, u, f[..., n:, :, :])
            a = torch.cat([a, c], -3)
            q = self.bg(g) + (b @ x[..., 4, None]).squeeze(-1)
        return a, h, p, b, q

    def forward(self, x, g, d, f):
        e = x[..., :2]
        avg = e.mean(-2)
        v = self.value(torch.cat([g, avg], -1)).squeeze(-1)
        parts = [g.unsqueeze(-2).expand(*e.shape[:-1], 14), x[..., 4:5]]
        h = p = b = q = None
        extra = 0
        if self.fast:
            f, h, p, b, q = self.traces(x, g, d, f)
            w = h.detach().transpose(-1, -2)
            w = w / (w.square().sum(-1, True) + 0.04).sqrt()
            parts.extend([w @ e, w.square() @ e, w.sum(-1, True)])
            if self.body:
                z = b.detach().transpose(-1, -2)
                z = z / (z.square().sum(-1, True) + 0.025).sqrt()
                parts.append(z)
                extra = (z @ self.cmd(g).unsqueeze(-1)).squeeze(-1)
        else:
            parts.append(avg.unsqueeze(-2).expand_as(e))
        return self.port(torch.cat(parts, -1)).squeeze(-1) + extra, v, p, h, q, b, f


def load(i):
    m = Brain(i)
    m.load_state_dict(torch.load(FILES[i], map_location="cpu", weights_only=True))
    return m.eval().requires_grad_(False)
