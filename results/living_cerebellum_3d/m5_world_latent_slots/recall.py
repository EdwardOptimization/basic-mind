"""Descriptive same-state comparison. No feedback into deployment."""

from analysis import *


@t.no_grad()
def recall(seed, name, f):
    net = load(seed)
    rows = []
    for phase in (4, 5, 6):
        idx = np.arange((phase - 1) * 180, (phase - 1) * 180 + 50)
        previous = f["state"][idx - 1, :12]
        slot = previous[:, :, 9].astype(int)
        mask = slot >= 0
        born = f["state"][:, :12, 8, None] > np.arange(5)
        first = born.argmax(0) // 180
        match = first[np.arange(12), slot] == phase - 4
        x, a, R, y = [T(f[k][idx, :12]) for k in ["s", "a", "R", "y"]]
        A = T(f["A"][:12])

        def err(z):
            p = net(x, a, A, R, T(z))[0]
            return (p[..., :11] - y[..., :11]).square().mean((-1, -2)).cpu().numpy()

        work = err(previous[:, :, :4])
        used = err(f["z"][idx, :12])
        assert np.array_equal(work[~mask], used[~mask])
        rows.append(
            [
                seed,
                name,
                phase,
                int(mask.sum()),
                int((mask & match).sum()),
                int((mask & (used < work)).sum()),
                float(used[mask].astype(float).sum()),
                float(work[mask].astype(float).sum()),
            ]
        )
    return rows


def table():
    rows = []
    for seed in seeds:
        for n in names:
            rows.extend(recall(seed, n, dict(np.load(f"raw/{seed}_{n}.npz"))))
    return pd.DataFrame(
        rows, columns="seed name phase calls matching wins sum_slot sum_work".split()
    )


if __name__ == "__main__":
    table().to_csv("results/recall.csv", index=False)
