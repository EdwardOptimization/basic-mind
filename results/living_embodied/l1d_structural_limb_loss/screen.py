from dev import *
import multiprocessing as mp


def noise(seed):
    r = np.random.default_rng(seed + 8000)
    n = r.normal(size=(16501, 38)) * 0.0005
    force = r.normal(size=(16500, 3)) * 0.2
    n[1500:3000] *= 10
    force[1500:3000] *= 10
    return n.astype("f"), force


def test(arg):
    seed, dead = arg
    q = Quad(seed)
    x = q.reset()
    n, F = noise(seed)
    r = []
    pen = 0
    for i in range(15000):
        u = np.tanh(f(x + n[i], A, np.tanh))
        x, v, c = q.step(u, dead if i >= 3000 else (), F[i])
        r.append(v)
        pen = max(q.pen, pen)
    return np.round(
        [
            np.mean(r[:1500]) * 1000,
            np.mean(r[3000:]) * 1000,
            np.mean(r[-3000:]) * 1000,
            pen * 1000,
            x[24],
        ],
        2,
    )


if __name__ == "__main__":
    with mp.Pool(8) as pool:
        for d in [
            (1, 3),
            (0, 1, 3),
            (0, 1, 5),
            (0, 1, 7),
            (0, 1, 2, 3),
            (1, 3, 5, 7),
            (0, 2),
            (0, 1),
            (0, 1, 4, 5),
            (0, 1, 6, 7),
            (0, 2, 5, 7),
            (1, 3, 4, 6),
        ]:
            print(d, pool.map(test, [(s, d) for s in [1, 2]]), flush=True)
