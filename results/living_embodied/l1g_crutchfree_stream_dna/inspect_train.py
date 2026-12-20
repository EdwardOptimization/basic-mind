from base import *


def net(a, x, w):
    for j, n in enumerate(w):
        m = x.size * n
        x = a[:m].reshape(n, -1) @ x + a[m : m + n]
        if j < 2:
            x = np.tanh(x)
        a = a[m + n :]
    return x


a = weights()
for seed in (1, 2, 3):
    q = Quad(seed)
    x = q.reset()
    n = 7000
    obs, f = weather(seed, n)
    log = []
    for t in range(n):
        y = x + obs[t]
        u = np.tanh(net(a, y, [128, 128, 8]))
        p = net(a[22536:], np.r_[y, u], [64, 64, 38]) * a[-38:]
        x, v, c = q.step(u, (1, 3) if 3000 <= t < 6000 else (), f[t], False)
        d = x + obs[min(t + 1, n - 1)] - y
        e = abs(p - d)
        log.append(
            [
                v,
                np.linalg.norm(e),
                np.linalg.norm(e / a[-38:]),
                np.linalg.norm(e) / (np.linalg.norm(d) + 0.01),
                *[(e * z / (z + abs(d))).max() for z in [0.001, 0.01, 0.05]],
                np.max(e * abs(p) / (0.01 + abs(d))),
                np.mean(abs(d)),
                np.dot(p, p - d),
            ]
        )
    for l, r in [(0, 1500), (1500, 3000), (3000, 3100), (3100, 6000), (6000, 7000)]:
        z = np.array(log[l:r])
        sm = z[: len(z) // 8 * 8].reshape(-1, 8, 10).mean(1)
        print(
            seed, l, np.round(z.mean(0), 3), np.round(np.percentile(sm, 95, axis=0), 3)
        )
