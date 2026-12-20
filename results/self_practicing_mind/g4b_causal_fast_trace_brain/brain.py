import torch
from torch import nn

ARMS = [
    "G4b-CausalFast",
    "G4b-PPOOnlyFast",
    "G4b-NoFastTrace",
    "G4b-RandomBrain",
    "Passive",
]
FILES = [
    "raw/" + s + ".pt"
    for s in ["causal_fast", "ppo_only_fast", "no_fast_trace", "random_brain"]
]


class Brain(nn.Module):
    def __init__(self, fast=True):
        super().__init__()
        self.fast = fast
        self.sensor = nn.Linear(3, 4)
        self.decay = nn.Parameter(torch.tensor([2.0, 3.0, 3.5, 4.0]))
        self.drive = nn.Parameter(torch.randn(4))
        self.read = nn.Sequential(
            nn.Linear(4, 8, bias=False), nn.Tanh(), nn.Linear(8, 1, bias=False)
        )
        self.base = nn.Linear(2, 1)
        self.local = nn.Sequential(nn.Linear(16, 24), nn.Tanh(), nn.Linear(24, 1))
        self.port = nn.Linear(14, 1)
        self.value = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 1))
        with torch.no_grad():
            self.port.weight.mul_(0.01)
            self.port.bias.zero_()
            self.local[-1].weight.mul_(0.2)
            self.local[-1].bias.zero_()

    def init(self, b, n):
        return torch.zeros(b, n, n, 4) if self.fast else torch.zeros(b, 1)

    def advance(self, x, f):
        # shared multiplicative RNN, input is the completed transition
        z = self.sensor(x[..., :3]).tanh().unsqueeze(-2)
        a = x[..., 3, None].unsqueeze(-3)
        return self.decay.sigmoid() * f + z * (a * self.drive).tanh()

    def heads(self, x, g, f):
        e = x[..., :2]
        v = self.value(torch.cat([g, e.mean(-2)], -1)).squeeze(-1)
        mu = self.port(g).expand_as(x[..., 0])
        if self.fast:
            H = self.read(f).squeeze(-1)
            local = self.local(
                torch.cat([e, g.unsqueeze(-2).expand(*e.shape[:-1], 14)], -1)
            )
            mu = mu + (H.transpose(-1, -2) @ local).squeeze(-1)
            pred = self.base(e).squeeze(-1) + (H @ x[..., 4, None]).squeeze(-1)
        else:
            local = self.local(
                torch.cat([e, g.unsqueeze(-2).expand(*e.shape[:-1], 14)], -1)
            )
            mu = mu + local.mean(-2) * x[..., 4]
            pred = H = x[..., 0] * 0
        return mu, v, pred, H

    def forward(self, x, g, f):
        if self.fast:
            f = self.advance(x, f)
        return (*self.heads(x, g, f), f)


def load(i):
    net = Brain(i != 2)
    net.load_state_dict(torch.load(FILES[i], map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False)
