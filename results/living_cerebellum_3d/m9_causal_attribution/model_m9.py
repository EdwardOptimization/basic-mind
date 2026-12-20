import os

os.environ.update(
    CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_CACHE_DISABLE="1", TMPDIR=os.getcwd()
)
import torch as t
from torch import nn
import torch.nn.functional as F
import numpy as np

assert "RTX 5080" in t.cuda.get_device_name()
t.cuda.set_per_process_memory_fraction(
    1.8 * 2**30 / t.cuda.get_device_properties(0).total_memory
)
t.set_num_threads(1)
t.use_deterministic_algorithms(True)


def T(x):
    return t.as_tensor(x, dtype=t.float32, device="cuda")


def sense(s, a, r, bias, old):
    x = s[..., : 12 if a == 3 else 13].copy()
    if a > 1:
        x[..., :11] += r.normal(size=x[..., :11].shape) * np.array(
            [0.003, 0.004] + [0.005] * 9
        )
        x[:, 0, :2] = 0
    if a == 2:
        x[:, 1:, 12] = old[:, 1:] + bias[:, 1:] + r.normal(0, 0.08, x[:, 1:, 12].shape)
    return x


def red(s):
    return t.maximum(s[..., 0].abs() / 1.04, s[..., 11] / 0.65) / 1.1162607669830322


def edge(s, A):
    G = A + A.mT
    w = G * (G.sum(-1, True) * G.sum(-2, True)).clamp_min(1).rsqrt()
    g = s[..., 2:5]
    p = g.unsqueeze(-2)
    q = g.unsqueeze(-3)
    return t.cat(
        [
            w.expand(*s.shape[:-1], 8)[..., None],
            w[..., None] * (p + q) * 0.5,
            w[..., None] * (p * q),
        ],
        -1,
    )


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Linear(d + 2, 32)
        self.msg = nn.ModuleList(nn.Linear(32, 64) for _ in range(2))
        self.blocks = nn.ModuleList(mlp(88, 48, 32) for _ in range(2))
        self.head = mlp(32, 32, d + 1)

    def forward(self, s, u, A):
        h = F.silu(
            self.enc(
                t.cat(
                    [
                        s,
                        u[..., None],
                        (t.arange(8, device=s.device) == 0).expand_as(u)[..., None],
                    ],
                    -1,
                )
            )
        )
        M = edge(s, A).movedim(-1, -3).contiguous()
        for layer, b in zip(self.msg, self.blocks):
            g, v = layer(h).tanh().split([8, 56], -1)
            v = v.unflatten(-1, (7, 8)).transpose(-2, -3)
            m = ((M @ v).transpose(-2, -3) * (1 + g.unsqueeze(-2))).flatten(-2)
            h = h + b(t.cat([h, m], -1))
        y = self.head(h)
        return s + y[..., :-1], y[..., -1]
