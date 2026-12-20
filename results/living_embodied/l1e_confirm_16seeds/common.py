import os
from pathlib import Path

for key in ("HOME", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
    os.environ[key] = os.getcwd()
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib, numpy as np, torch, json
from quad_env import Quad

warm = Path("assets/warm.pt")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


assert sha(warm) == "d525c99ff76c59bf78650b66fc47d911bd403c522b856ce8de7020e92d1b325d"
ck = torch.load(warm, map_location="cpu", weights_only=False)
actor = [v.numpy() for v in ck["actor"].values()]


def net(x, a=actor):
    A, b, B, c, C, d = a
    h = np.tanh(B @ np.tanh(A @ x + b) + c)
    return h, C @ h + d


def weather(s, n):
    r = np.random.default_rng(20000 + s)
    k = np.ones((n, 1))
    k[1500:3000] = 10
    return (r.normal(size=(n, 38)) * 0.0005 * k).astype("f"), r.normal(
        size=(n, 3)
    ) * 0.2 * k


pred = [v.numpy() for v in ck["pred"].values()]


class Gate:
    def __init__(self, n):
        self.n = n
        self.count = np.zeros(n, int)
        self.err = np.zeros(n)
        self.mask = np.zeros(n, bool)
        self.off = 0
        self.expect = None

    def check(self, x):
        j = slice(self.n, 2 * self.n)
        if self.expect is not None:
            speed = abs(x[j])
            self.count = np.where(speed < 0.017, self.count + 1, 0)
            self.err = np.where(speed < 0.017, self.err + abs(self.expect - x[j]), 0)
            if self.mask.any():
                self.off = self.off + 1 if max(speed[self.mask]) > 0.08 else 0
                if self.off >= 1:
                    self.mask[:] = False
                    self.off = 0
                    self.count[:] = 0
                    self.err[:] = 0
            else:
                candidate = (self.count >= 8) & (self.err > self.count * 0.105)
                if candidate.sum() >= 2:
                    self.mask = candidate
        return bool(self.mask.any())

    def predict(self, x, u):
        j = slice(self.n, 2 * self.n)
        self.expect = (
            x[j] + net(np.concatenate((x, u)), pred)[1][j] * ck["scale"].numpy()[j]
        )


B = None


def basis_load():
    return dict(np.load("assets/healthy_basis.npz"))
