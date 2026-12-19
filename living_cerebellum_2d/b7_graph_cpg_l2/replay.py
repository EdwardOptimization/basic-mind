"""Independent NumPy reconstruction of the full arm's macro decisions."""

import numpy as np


def replay(d, cfg):
    _, _, initial, stride, pen, safe, stall, pain = map(np.float32, cfg)
    topology = d["A"]
    G = topology + topology.transpose(0, 2, 1)
    B, n = G.shape[:2]
    red = d["red"][:, 0]
    speed = np.abs(d["speed"][:, 0])
    dx = d["dx"][:, 0]
    history = d["snap"][:, 0]
    noise = d["noise"]
    a = np.full((B, n), initial, np.float32)
    phase = np.zeros_like(G)
    champion = a.copy()
    record = phase.copy()
    score = np.full((B, 1), -1e6, np.float32)
    scale = np.ones_like(score)
    flags = np.zeros_like(a, dtype=bool)
    previous = np.zeros_like(score)
    for k in range(21):
        expected = np.concatenate(
            [
                z.ravel()
                for z in (
                    a,
                    phase,
                    np.zeros_like(a),
                    champion,
                    record,
                    score,
                    scale,
                    flags,
                    previous,
                )
            ]
        )
        np.testing.assert_allclose(
            expected, history[k] if k < 20 else d["end"][0], rtol=1e-5, atol=2e-6
        )
        if k == 20:
            return
        sl = slice(k * 50, k * 50 + 50)
        vx = dx[sl].cumsum(axis=0)[-1, :, None]
        rates = red[sl].sum(axis=0) / 50
        slow = speed[sl].cumsum(axis=0)[-1] / 50
        utility = vx - pen * np.maximum(0, rates.mean(1, keepdims=True) - safe) ** 2
        warning = (rates > pain) | (slow < stall)
        injured = warning & flags
        flags = warning
        global_search = (
            (vx < previous - 0.07) & (vx < 0) & ~injured.any(1, keepdims=True)
        )
        previous = vx
        improved = utility > score
        idx = improved[:, 0]
        champion[idx] = a[idx]
        record[idx] = phase[idx]
        score[~idx] *= 0.94
        score[idx] = utility[idx]
        scale[idx] *= 1.12
        scale[~idx] *= 0.84
        np.clip(scale, 0.12, 1.25, out=scale)
        z = noise[k, : B * n * n].reshape(B, n, n)
        edge = (z - z.transpose(0, 2, 1)) * 0.70710678 * G
        h = noise[k, B * n * n :].reshape(B, n)
        radius = stride * scale
        amp_update = 0.2 * radius * h
        amp_update[injured] = 0
        champion[injured] *= np.float32(0.65)
        np.clip(champion, 0.05, 1.35, out=champion)
        a = np.clip(champion + amp_update, 0.05, 1.35)
        widths = np.broadcast_to(radius[:, :, None], G.shape).copy()
        mask = injured[..., None] | injured[:, None, :] | global_search[..., None]
        widths[mask] = np.maximum(widths[mask], 0.85)
        phase = np.clip(record + widths * edge, -np.pi, np.pi)
