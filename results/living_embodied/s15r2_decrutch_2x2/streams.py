import runtime
import numpy as np


def streams(s, L, storm=False):
    rng = np.random.default_rng
    noise = rng(20000 + s).normal(size=(50 * L, 62))
    noise[:, :50] *= 0.005
    wind = rng(40000 + s).normal(size=(L, 3)) * [0.2, 0.2, 0.05]
    if storm:
        noise[1000:2000, :50] *= 10
        wind[20:40] *= 10
    r = rng(90000 + s)
    u = r.normal(size=(L // 6, 3))
    u *= (1.2 * np.cbrt(r.random(len(u))) / np.linalg.norm(u, axis=1))[:, None]
    return noise, wind, u


def gpu_data(g):
    wx = np.empty((4, 12000, 65), "f")
    go = np.empty((4, 40, 3), "f")
    for i in range(4):
        n, w, z = streams(1000 + 500 * (i // 2) + 2 * (g - 1) + i % 2, 240)
        wx[i, :, :62] = n
        wx[i, :, 62:] = w.repeat(50, 0)
        go[i] = z
    return wx, go
