from run_m6b import *
from train_m6b import dataset


@t.no_grad()
def evaluate(seed, name):
    net = prior(seed)
    A, S, R, U, dep = dataset(seed, name, 12, 200)
    assert dep.max() < 0.026
    m = RLS(S[:, 0], (0.98, 0.1))
    rows = []
    for i in range(200):
        if 40 <= i <= 180 and i % 10 == 0:
            s = r = S[:, i]
            a = b = R[:, i]
            for j in range(1, 21):
                u = U[:, i + j]
                p, _ = net(s, u, A, a)
                z, _ = m.pred(r[:, None], u[:, None], A)
                a, s = roll(a, s, p)
                b, r = roll(b, r, z[:, 0])
                if j in (10, 20):
                    rows.append(
                        t.stack([S[:, i + j, 0, 5:8], s[:, 0, 5:8], r[:, 0, 5:8]]) * 2
                    )
        m.update(S[:, i], U[:, i + 1], A, S[:, i + 1])
    y = t.stack(rows).cpu().numpy().reshape(15, 2, 3, 12, 3)
    assert np.isfinite(y).all()
    return y, dep.cpu().numpy()


def score(y):
    return np.sqrt(
        ((y[:, :, 1:] - y[:, :, :1]) ** 2).sum((0, 3, 4))
        / (y[:, :, :1] ** 2).sum((0, 3, 4))
    )


if __name__ == "__main__":
    for seed in map(int, sys.argv[1:]):
        for name in names:
            y, d = evaluate(seed, name)
            np.savez(
                ("dev" if seed < 3 else "raw") + f"/open/{seed}_{name}.npz", y=y, d=d
            )
            print(seed, name, score(y), d.max(), flush=True)
