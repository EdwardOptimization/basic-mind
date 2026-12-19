from soup_env import *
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

    def update(self, s, a, z, e):
        x = cat(e, s, a[..., None], reflex(s)[..., None], z)
        return (z + 0.2 * self.LocalFastUpdater(x).tanh()).clamp(-10, 10)


def features(s, a, A):
    G = A + A.T
    return cat(s, a[..., None], t.ones_like(a[..., None]), (G @ s) / G.sum(1, True))


class Online:
    def __init__(self, s, kind, hp):
        B, n, _ = s.shape
        self.bp = kind == "BP"
        if self.bp:

            def param(i, j):
                return nn.Parameter((t.rand(B, n, i, j, device=D) * 2 - 1) / i**0.5)

            self.W = [param(18, 24), param(25, 9)]
            self.opt = t.optim.Adam(self.W, lr=hp)
        else:
            self.P = t.eye(18, device=D) / hp[1]
            self.W = t.zeros(B, n, 18, 9, device=D)
            self.lam = hp[0]

    def predict(self, s, a, A):
        x = features(s, a, A)
        if self.bp:
            h = fn.silu(mv(self.W[0].mT, x))
            y = mv(self.W[1].mT, cat(h, t.ones_like(a[..., None])))
        else:
            y = mv(self.W.mT, x)
        return s + y[..., :8], y[..., 8]

    def learn(self, s, a, A, target, label):
        if self.bp:
            with t.enable_grad():
                self.opt.zero_grad()
                p, r = self.predict(s, a, A)
                loss = (
                    (p - target).square().mean(-1)
                    + 0.1
                    * fn.binary_cross_entropy_with_logits(r, label, reduction="none")
                ).sum()
                loss.backward()
                self.opt.step()
        else:
            x = features(s, a, A)
            px = mv(self.P, x)
            gain = px / (self.lam + (px * x).sum(-1, True))
            self.P = (self.P - gain.unsqueeze(-1) * px.unsqueeze(-2)) / self.lam
            err = cat(target - s, label[..., None]) - mv(self.W.mT, x)
            self.W = self.W + gain.unsqueeze(-1) * err.unsqueeze(-2)


class Residual:
    def __init__(self, s, net, kind, hp):
        self.net = net
        self.zero = t.zeros_like(s)
        self.W = s.new_zeros(*s.shape[:-1], 18, 9)
        self.hp = hp
        if kind == "PriorR":
            self.P = t.eye(18, device=D) / hp[1]

    def predict(self, s, a, A):
        p, r = self.net(s, a, self.zero, A)
        y = mv(self.W.mT, features(s, a, A))
        return p + y[..., :8], (r.sigmoid() + y[..., 8]).clamp(0, 1)

    def learn(self, x, e):
        if hasattr(self, "P"):
            lam, _ = self.hp
            px = mv(self.P, x)
            g = px / (lam + (px * x).sum(-1, True))
            self.P = (self.P - g.unsqueeze(-1) * px.unsqueeze(-2)) / lam
        else:
            eta, gamma, eps = self.hp
            g = eta * x / (eps + x.square().sum(-1, True))
            self.W = (1 - gamma) * self.W
        self.W = self.W + g.unsqueeze(-1) * e.unsqueeze(-2)
