import numpy as np
from soup_3d_m7b import Body
from pathlib import Path


def replay(path):
    seed, name = path.stem.split("_")
    z = np.load(path)
    u, depth, a = z["u"], z["depth"], z["track"]
    assert depth.shape == (*u.shape[:2], 5) and depth.max() == z["peak"] < 0.026
    assert z["gpu"] < 2.5 * 2**30
    for b in range(u.shape[1]):
        w = Body(name, int(seed), 0, b)
        assert w.start == 0
        hits = 0
        for step, action in enumerate(u[:, b]):
            p = w.d.subtree_com[1, :2].copy()
            r = w.d.xmat[1]
            heading = np.arctan2(r[3], r[0])
            assert np.array_equal(w.tick(action), depth[step, b])
            i = step + len(a) - len(u)
            if i < 0:
                continue
            progress, inv, risk, slot, yaw, x, y, g, h = a[i, :, b]
            if not i or hit:
                assert abs(np.hypot(g - p[0], h - p[1]) - 1) < 1e-10
                angle = np.arctan2(h - p[1], g - p[0]) - heading
                delta = np.arctan2(np.sin(angle), np.cos(angle))
                assert np.pi / 3 <= abs(delta) <= 2 * np.pi / 3 and (
                    not i or sign * delta < 0
                )
                sign = np.sign(delta)
            else:
                assert (g, h) == tuple(a[i - 1, 7:, b])
            q = w.d.subtree_com[1, :2]
            assert (x, y) == tuple(q)
            r = w.d.xmat[1]
            assert yaw == np.arctan2(r[3], r[0])
            state = w.obs()[0]
            assert inv == (state[0, 4] >= 0)
            s = state[1:]
            assert risk == np.mean(
                (abs(s[:, 0]) / 1.04 > 1.1162607669830322)
                | (s[:, 11] / 0.65 > 1.1162607669830322)
                | (abs(s[:, 12]) / 0.94 > 1.1162607669830322)
            )
            d = np.hypot(g - x, h - y)
            assert abs(progress - (np.hypot(g - p[0], h - p[1]) - d)) < 1e-12
            hit = d <= 0.22
            hits += hit
        assert hits == z["hits"][b]
    return int(np.prod(u.shape[:2]))
