"""Independent float64 replay of Full's afferents and slow learning from trauma snapshots."""

import numpy as np


def replay(z, n):
    a = z["states"][:, 0]
    d = z["data"][:, 3].astype(float)
    hit = z["hit"]
    h = 166 * n
    psi = a[:, :, h : h + 4]
    gates, _, streak, surprise, cool = np.split(
        a[:, :, h + 4 : h + 4 + 5 * n], 5, axis=-1
    )
    ph = h + 4 + 5 * n
    cov = a[:, :, ph : ph + 121].reshape(600, 24, 11, 11)
    weights = a[:, :, ph + 121 : ph + 143].reshape(600, 24, 11, 2)
    P = np.tile(np.eye(11), (24, 1, 1))
    W = np.zeros((24, 11, 2))
    g = np.ones_like(hit)
    timer = np.zeros_like(g)
    high = np.zeros_like(g)
    red = np.zeros_like(g)
    cmd = np.tile([1.0, 16.0, 2.0, 0.0], (24, 1))
    for i in range(600):
        high = (high + 1) * (a[i, :, 2 * n : 3 * n] > 0.97)
        assert np.array_equal(high, surprise[i])
        r = streak[i] > 0
        assert np.allclose(r.mean(1), d[i, :, 1]) and np.array_equal(
            (r * hit).sum(1), d[i, :, 2]
        )
        red += r
        end = i % 50 == 49
        event = ((streak[i] >= 14) | (high >= 4) | (end & (red > 24))) & (timer == 0)
        assert np.array_equal(event.any(1), d[i, :, 5])
        assert np.array_equal((event * hit).sum(1), d[i, :, 9])
        assert np.allclose((event * (1 - hit)).sum(1) / (n - 1), d[i, :, 10])
        timer = np.where(event, 50, np.maximum(timer - 1, 0))
        g = np.where(event, np.maximum(0.55 * g, 0.1), np.minimum(1, g + 0.0008))
        assert np.allclose(g, gates[i], atol=1e-6) and np.array_equal(timer, cool[i])
        P *= 1 + 0.3 * event.any(1)[:, None, None]
        if end:
            x = (cmd - [1, 16, 2, 0]) / [0.25, 2, 0.4, 0.1]
            X = np.c_[np.ones(24), x, x * x, np.sin(cmd[:, 2]), np.cos(cmd[:, 2])]
            y = d[i - 49 : i + 1, :, :2].sum(0) / [1, 50]
            e = y - np.einsum("bi,bij->bj", X, W)
            np.testing.assert_allclose(abs(e), d[i, :, 11:], atol=2e-5)
            v = P @ X[..., None]
            gain = v / (1 + (X[..., None] * v).sum(1, keepdims=True))
            W += gain * e[:, None, :]
            P -= gain @ v.transpose(0, 2, 1)
            cmd = psi[i].astype(float)
            red *= 0
        assert np.array_equal(psi[i], cmd)
        assert np.max(abs(P - cov[i])) < 2e-5
        assert np.max(abs(W - weights[i])) < 2e-5
