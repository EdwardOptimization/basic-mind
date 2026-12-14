"""Census of D152 archived rows only. No simulator, new worlds or selection."""

from lab10 import *
import csv


def main(root):
    x = np.load(root / "parents.npy")
    assert x.shape == (16, 9, 120)
    groups = []
    for a, axis in enumerate(AXES[:8]):
        pop = x[:, a, :].astype(np.int64)
        rs = []
        raw = []
        for c in range(16):
            line = c * 8 + a
            directory = "local" if line % 32 < 21 else "cloud/out"
            with np.load(root / directory / ("line_%03d.npz" % line)) as z:
                units = z["steps"]
                equal(pop[c].astype(np.int8), z["best"][-1])
                raw.append(units)
                rs.append(z["pay"].mean(axis=1) / 64 / 240)
                assert np.all(units[:, 0] == z["pay"].sum(1))
                assert np.all(units[:, 0] >= units[:, 3] - units[:, 4] - units[:, 5])
                assert np.all(units[:, 1] <= 192 * 64 * 2304)
                assert np.all(units[:, 1] >= units[:, 2])
                assert np.all(units[:, 9] >= units[:, 10]) and np.all(
                    units[:, 9] >= units[:, 13]
                )
        raw = np.array(raw)
        assert raw.shape == (16, 256, 15)
        for g in [0, 15, 63, 127, 191, 255]:
            act, live, edge, silent, dual = (
                raw[:, g, :][:, [2, 1, 8, 12, 10]].sum(0).tolist()
            )
            groups.append(
                dict(
                    axis=axis,
                    generation=g,
                    R=float(np.mean(np.array(rs)[:, g])),
                    live=live,
                    act=act,
                    bond=edge,
                    quiet=silent,
                    dual=dual,
                    per_1k=[round(1000 * v / act, 3) for v in [edge, silent, dual]],
                    active=[int(np.count_nonzero(raw[:, g, j])) for j in (8, 12, 10)],
                )
            )
    g = x[:, 0].astype(int)
    raw = g[:, [96, 97, 103, 104, 106, 107, 109, 110, 111]]
    gamma = np.clip(44 + g[:, 107], 0, 63)
    alpha = np.clip(11 + np.trunc(g[:, 109] / 5).astype(int), 1, 16)
    with (root / "parents.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            "cluster g96 g97 g103 g104 g106 g107 g109 g110 g111 discount_64 rate_16 untried_q".split()
        )
        for c in range(16):
            w.writerow([c, *raw[c], gamma[c], alpha[c], 8 * np.clip(g[c, 106], 0, 48)])
    put(root / "census.json", groups)
    for group in groups[:6]:
        print(group)
    print(
        "G110 extrema",
        g[:, 110].min(),
        g[:, 110].max(),
        "discount",
        gamma,
        "rate",
        alpha,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
