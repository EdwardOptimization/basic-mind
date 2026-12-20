"""Generic local streaming plasticity. One scalar feedback per transition."""

import numpy as np


class Stream:
    def __init__(self, n, d, B, seed, dense=False, dna=None, learn=True):
        self.B = B
        self.dense = dense
        self.learn = learn
        self.w = np.zeros((n, d + 1 if dense else B["proj"].shape[1] + 2))
        self.e = self.w.copy()
        self.state = np.zeros((self.w.size, 3))
        self.base = 0.0
        self.i = 0
        self.r = np.random.default_rng(seed + 50000)
        self.dna = dna
        if dna is not None:
            self.A, self.b, self.C, self.c = np.split(dna, [120, 140, 220])
            self.A = self.A.reshape(6, 20)
            self.C = self.C.reshape(20, 4)

    def tick(self):
        if self.i % 35 == 0:
            self.xi = self.r.standard_normal(self.w.shape)
        self.i += 1

    def act(self, h, y):
        w = self.w + 0.13 * self.xi
        if self.dense:
            z = np.append(h, 1.0)
            z *= 2.2 / np.linalg.norm(z)
            a = y + w @ z
            self.pre = np.broadcast_to(z, w.shape)
        else:
            z = np.clip((h - self.B["mu"]) @ self.B["proj"], -3, 3)
            u = np.tanh(y)
            a = y + w[:, :-2] @ z + w[:, -2] + w[:, -1] * u
            self.pre = np.column_stack(
                (np.broadcast_to(z, (len(y), len(z))), np.ones(len(y)), u)
            )
        return np.tanh(a).astype("f")

    def update(self, v):
        if not self.learn:
            return
        td = v - self.base
        self.base += 0.004 * td
        self.e += 0.15 * (self.xi - self.e)
        dw = 0.006 * td * self.e
        if self.dna is not None:
            x = np.column_stack(
                (self.pre.ravel(), self.e.ravel(), np.full(self.w.size, td), self.state)
            )
            out = np.tanh(np.tanh(x @ self.A + self.b) @ self.C + self.c)
            self.state += 0.08 * (out[:, 1:] - self.state)
            dw = dw * np.exp(1.5 * out[:, 0].reshape(dw.shape))
        self.w = np.clip(self.w + dw, -0.9, 0.9)
