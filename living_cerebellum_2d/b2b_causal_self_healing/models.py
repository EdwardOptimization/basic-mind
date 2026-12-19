from soup_step import *
from torch import nn
import torch.nn.functional as fn


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c))


def cat(*args):
    return t.cat(args, -1)


class GraphWorldModel(nn.Module):
    def __init__(self, hops=2, fast=True):
        super().__init__()
        self.fast = fast
        self.enc = nn.Linear(17, 32)
        self.blocks = nn.ModuleList([mlp(96, 40, 32) for _ in range(hops)])
        self.head = mlp(32, 32, 9)
        if fast:
            self.LocalFastUpdater = mlp(26, 32, 8)

    def forward(self, s, a, z, A):
        h = fn.silu(self.enc(cat(s, a[..., None], z)))
        for layer in self.blocks:
            h = h + layer(cat(h, A @ h, A.T @ h))
        y = self.head(h)
        return s + y[..., :8], y[..., 8]


def features(s, a, A):
    G = A + A.T
    return cat(s, a[..., None], t.ones_like(a[..., None]), (G @ s) / G.sum(1, True))


class Residual:
    def __init__(self, s, net, hp):
        self.net, self.hp = net, hp
        self.W = s.new_zeros(*s.shape[:-1], 18, 9)
        self.b = s.new_zeros(s.shape[:-1])

    def predict(self, s, a, A):
        p, r = self.net(s, a, t.zeros_like(s), A)
        y = mv(self.W.mT, features(s, a, A))
        return p + y[..., :8], (r + y[..., 8]).sigmoid()

    def learn(self, x, e, i):
        eta = 0.05
        m = t.zeros_like(self.b)
        if self.hp:
            high, tau, alpha = self.hp
            err = e[..., :8].norm(dim=-1)
            if i == 0:
                self.b = err
            m = (4 * (err / (self.b + 0.05) - tau)).sigmoid()
            eta = (0.05 + (high - 0.05) * m)[..., None]
            self.b = self.b + alpha * (err - self.b)
        g = eta * x / (1 + x.square().sum(-1, True))
        self.W = 0.999 * self.W + g.unsqueeze(-1) * e.unsqueeze(-2)
        return m


def load(seed):
    path = C / f"raw/dev{seed}.pt" if seed < 3 else B1 / f"raw/{seed}_NoZ.pt"
    net = GraphWorldModel(fast=False).to(D)
    net.load_state_dict(t.load(check(path), map_location=D, weights_only=True))
    net.eval().requires_grad_(False)
    return net


class Bank:
    # NoZ, Logit, Mod, Frozen, PriorR, Online
    def __init__(self, net, s, dev):
        self.net, self.dev = net, dev
        if dev:
            return
        self.nl = Residual(s[1:4], net, anchor["best"])
        self.W = s.new_zeros(*s[-2:].shape[:-1], 18, 9)
        self.P = t.eye(18, device=D) / s.new_tensor([10.0, 1.0]).view(2, 1, 1, 1, 1, 1)
        self.lam = s.new_tensor([0.995, 0.97]).view(2, 1, 1, 1, 1)

    def predict(self, s, a, A):
        v = s if self.dev else s[:-1]
        p, r = self.net(v, a[: len(v)], t.zeros_like(v), A)
        if self.dev:
            return p, r.sigmoid()
        W = t.cat([self.nl.W, self.W])
        y = mv(W[:, :, None].mT, features(s[1:], a[1:], A))
        return (
            t.cat([p[:1], p[1:] + y[:-1, ..., :8], s[-1:] + y[-1:, ..., :8]]),
            t.cat(
                [
                    r[:1].sigmoid(),
                    (r[1:4] + y[:3, ..., 8]).sigmoid(),
                    (r[4:] + 0).sigmoid().add(y[3:4, ..., 8]).clamp(0, 1),
                    y[4:, ..., 8].clamp(0, 1),
                ]
            ),
        )

    def update(self, s, a, A, z, i):
        if self.dev:
            return
        p, r = self.predict(s[:, :, None], a[:, :, None], A)
        x = features(s, a, A)
        label = (reflex(z) >= 0.5).float()
        e = cat(z - p[:, :, 0], (label - r[:, :, 0])[..., None])
        # Linear RLS has an unclipped innovation.
        e[-1] = cat(z[-1] - s[-1], label[-1, ..., None]) - mv(self.W[-1].mT, x[-1])
        px = mv(self.P, x[-2:])
        g = px / (self.lam + (px * x[-2:]).sum(-1, True))
        self.P = (self.P - g.unsqueeze(-1) * px.unsqueeze(-2)) / self.lam.unsqueeze(-1)
        self.W += g.unsqueeze(-1) * e[-2:].unsqueeze(-2)
        M = self.nl
        err = e[2:4, ..., :8].norm(dim=-1)
        hi, tau, alpha = M.hp
        b = M.b[1:] if i else err
        eta = 0.05 + (hi - 0.05) * (4 * (err / (b + 0.05) - tau)).sigmoid()
        k = 1 if i >= 120 else 2
        M.b[1 : k + 1] = (b + alpha * (err - b))[:k]
        h = x[1 : k + 2]
        gain = (
            t.cat([t.full_like(eta[:1], 0.05), eta[:k]])[..., None]
            * h
            / (1 + h.square().sum(-1, True))
        )
        M.W[: k + 1] = 0.999 * M.W[: k + 1] + gain.unsqueeze(-1) * e[
            1 : k + 2
        ].unsqueeze(-2)
