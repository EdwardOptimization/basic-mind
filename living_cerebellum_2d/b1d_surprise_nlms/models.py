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

def features(s, a, A):
    G = A + A.T
    return cat(s, a[..., None], t.ones_like(a[..., None]), (G @ s) / G.sum(1, True))


class Residual:
    def __init__(self,s,net,hp):
        self.net,self.hp=net,hp
        self.W=s.new_zeros(*s.shape[:-1],18,9)
        self.b=s.new_zeros(s.shape[:-1])

    def predict(self,s,a,A):
        p,r=self.net(s,a,t.zeros_like(s),A)
        y=mv(self.W.mT,features(s,a,A))
        return p+y[...,:8],(r+y[...,8]).sigmoid()

    def learn(self,x,e,i):
        eta=.05
        m=t.zeros_like(self.b)
        if self.hp:
            high,tau,alpha=self.hp
            err=e[...,:8].norm(dim=-1)
            if i==0:
                self.b=err
            m=(4*(err/(self.b+.05)-tau)).sigmoid()
            eta=(.05+(high-.05)*m)[...,None]
            self.b=self.b+alpha*(err-self.b)
        g=eta*x/(1+x.square().sum(-1,True))
        self.W=.999*self.W+g.unsqueeze(-1)*e.unsqueeze(-2)
        return m
