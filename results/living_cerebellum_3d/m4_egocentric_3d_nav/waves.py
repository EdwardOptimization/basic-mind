from soup_3d_m4 import *
from itertools import product


def trial(args):
    name, seed, ice, f, bias, amp, k, scale = args
    w = World(name, seed, 0)
    w.switch(ice, False)
    x, y, yaw = w.geometry()
    hip = w.m.jnt_axis[1:, 0]
    diag = np.sign(x * y)
    if len(np.unique(x)) == 3:
        diag = y * np.where(abs(x) < 0.01, -1, 1)
    phase = (1 - abs(y)) * np.arange(len(y)) * k + abs(y) * (
        np.pi * (diag < 0) + 1.57 * (1 - hip)
    )
    p, h, _ = w.pose()
    target = p + 0.7 * np.array([0.5, (-1) ** seed * 0.8660254])
    inv = 0
    peak = 0
    hits = 0
    best = 1
    gain = 0
    align = []
    for i in range(500):
        r = target - p
        d = np.linalg.norm(r)
        s = (r[1] * h[0] - r[0] * h[1]) / d
        align.append(r @ h / d)
        steer = bias * np.clip(2 * s, -1, 1)
        g = (
            amp
            * np.sin(i * 2 * np.pi * f / 50 + phase)
            * (1 - hip + hip * y * 0.7)
            * (1 - 0.85 * steer * y * (1 - hip))
            * (1 - yaw + yaw * scale)
            + 0.32 * yaw * steer
        )
        u = np.clip(2.3 * (g - w.d.qpos[7:]) - 0.105 * w.d.qvel[6:], -0.4, 0.4)
        peak = max(peak, *w.move(u))
        p, h, z = w.pose()
        inv += z < 0
        dist = np.linalg.norm(target - p)
        gain += d - dist
        best = min(best, dist)
        if dist < 0.18:
            hits += 1
            target = p + 0.7 * (
                0.5 * h + (-1) ** (seed + hits) * 0.8660254 * np.array([-h[1], h[0]])
            ) / np.linalg.norm(h)
    return [*args, gain * 100, hits, inv / 500, peak * 1000, best, np.mean(align)]


if __name__ == "__main__":
    import multiprocessing as mp, csv

    jobs = [
        ("Snake6", s, i, f, b, 0.55, k, r)
        for s, i, f, b, k, r in product(
            [1, 2],
            [0, 1],
            [-3, -2, -1, 1, 2, 3],
            [-1, 1],
            [0.4, 0.7, 1, 1.3],
            [0.05, 0.35],
        )
    ]
    with mp.Pool(12) as pool, open("waves.csv", "w") as file:
        out = csv.writer(file)
        out.writerow(
            "name seed ice f steer amp k scale speed hits inverted peak best cos".split()
        )
        out.writerows(pool.map(trial, jobs))
