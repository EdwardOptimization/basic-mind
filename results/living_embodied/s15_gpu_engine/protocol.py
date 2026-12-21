"""The B2 formal developer schedule. No external experiment code is executed."""

import runtime  # noqa: F401  (isolate caches before importing Warp or NumPy)
import numpy as np


def streams(start, n, calm=False):
    count = {8201: 16, 8217: 8, 8001: 8}[start]
    assert n in (6, 8)
    x = np.zeros((count, 16500, 49))
    goals = np.empty((count, 2048, 2))
    d = 3 * n + 14
    for i, s in enumerate(range(start, start + count)):
        rng = np.random.default_rng(20000 + s)
        x[i, :, :d] = rng.normal(size=(16500, d)) * 0.0005
        x[i, :, d : d + 3] = rng.normal(size=(16500, 3)) * 0.2
        if not calm:
            x[i, 1500:3000, :41] *= 10
        x[i, :, 41 : 41 + n] = np.random.default_rng(40000 + s).normal(size=(16500, n))
        a, l = np.random.default_rng(s).uniform([-np.pi, 0.6], [np.pi, 1], (2048, 2)).T
        goals[i] = np.stack([l * np.cos(a), l * np.sin(a)], 1)
    return x, goals


def score(c):
    """Input axes candidate x arena x seed x component."""
    h, s, a, p, r, ok, survive, live, passed, checks = np.moveaxis(c, -1, 0)
    other = (
        52 * ok
        + 58 * survive
        + 80 * live
        + 55 * passed
        + 48 * np.tanh(s / 100)
        + 65 * np.tanh(a / 100)
        + 110 * np.tanh(p / 85)
        + 27 * np.tanh(r / 100)
    ).mean((1, 2))
    q = h[:, :3].mean((1, 2))
    cr = h[:, 3].mean(1)
    return (
        other
        + 47.5 * (np.tanh(q / 115) + np.tanh(cr / 115))
        + 120 * np.tanh(np.minimum(q, cr) / 115)
    )


class PGPE:
    def __init__(self, pairs=128):
        self.pairs = pairs
        self.rng = np.random.default_rng(151012)
        self.m = np.zeros(60)
        self.v = self.m.copy()
        self.sd = np.ones(60)

    def ask(self):
        self.z = self.rng.standard_normal((self.pairs, 60))
        return (self.m + np.concatenate((self.z, -self.z)) * self.sd).astype("f")

    def update(self, scores):
        k = self.pairs
        u = np.empty(2 * k)
        u[np.argsort(scores, kind="stable")] = np.linspace(-0.5, 0.5, 2 * k)
        grad = ((u[:k] - u[k:])[:, None] * self.z / self.sd).mean(0)
        self.v = 0.82 * self.v + 0.20 * grad / (np.linalg.norm(grad) + 1e-20)
        self.v *= min(1, 0.46 / (np.linalg.norm(self.v) + 1e-20))
        self.m += self.v
        ds = (((u[:k] + u[k:]) * 0.5)[:, None] * (self.z**2 - 1)).mean(0)
        self.sd = np.clip(
            self.sd * np.exp(np.clip(0.32 * ds - 0.007, -0.065, 0.065)), 0.13, 1.35
        )


def pool(centers, genes, scores):
    picks = np.rint(np.linspace(0, 199, 8)).astype(int)
    cand = [centers[i] for i in picks]
    tags = [f"mean_{i}" for i in picks]
    for j in np.argsort(-np.array(scores).ravel(), kind="stable"):
        i, k = divmod(j, len(genes[0]))
        if not any(np.array_equal(genes[i][k], c) for c in cand):
            cand.append(genes[i][k])
            tags.append(f"draw_{i}_{k}")
        if len(cand) == 12:
            break
    return np.array(cand, "f"), tags


def selection(c):
    h = c[..., 0][:, [0, 3]].mean(2)
    up = c[..., 5][:, [0, 3]].sum(2)
    valid = ((h >= 80) & (up >= 7)).all(1)
    assert valid.shape == (len(c),)
    values = score(c)
    return int(values.argmax()), valid, values
