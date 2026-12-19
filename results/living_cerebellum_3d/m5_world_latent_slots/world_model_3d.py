import os
from pathlib import Path

os.environ.update(
    CUBLAS_WORKSPACE_CONFIG=":4096:8", TMPDIR=str(Path.cwd()), CUDA_CACHE_DISABLE="1"
)
import torch as t
from torch import nn
import numpy as np

t.set_num_threads(1)
t.use_deterministic_algorithms(True)
assert "5080" in t.cuda.get_device_name()
t.cuda.set_per_process_memory_fraction(
    1.8e9 / t.cuda.get_device_properties(0).total_memory
)
D = "cuda"


def T(x):
    return t.as_tensor(x, dtype=t.float32, device=D)


def cat(*x):
    return t.cat(x, -1)


def red(s):
    return t.maximum(s[..., 0].abs() / 1.04, s[..., 11] / 0.65)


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


class WorldNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = mlp(25, 48, 32)
        self.code = mlp(32, 24, 4)
        self.node = mlp(13, 48, 36)
        self.film = nn.Linear(4, 72)
        self.blocks = nn.ModuleList(mlp(78, 40, 36) for _ in range(2))
        self.head = mlp(36, 40, 12)

    def encode(self, s, a, y):
        h = self.context(cat(s, a[..., None], (y - s) * 4))
        return self.code(h.mean((-3, -2))).tanh()

    def forward(self, s, a, A, R, z):
        assert s.shape[-1] == 12
        g, b = self.film(z[..., None, :]).chunk(2, -1)
        h = self.node(cat(s, a[..., None])) * (1 + g) + b
        W = A + A.mT
        v = W.sum(-1, True).clamp_min(1).rsqrt()
        W = W * (v * v.mT)
        rot = (R.mT @ (W @ R[..., :, :2].flatten(-2)).unflatten(-1, (3, 2))).flatten(-2)
        for layer in self.blocks:
            h = h + layer(cat(h, W @ h, rot.expand_as(h[..., :6])))
        p = s + self.head(h)
        return p, 10 * (red(p) - 1)


def path(seed):
    return Path("dev" if seed < 3 else "raw") / f"{seed}_SymNorm3DWorld.pt"


def load(seed):
    net = WorldNet().cuda()
    net.load_state_dict(t.load(path(seed), weights_only=True))
    return net.requires_grad_(False).eval()
