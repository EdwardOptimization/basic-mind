from analysis import *
from scipy.special import stdtr


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=2e-8, atol=2e-10, equal_nan=True)


def read(key):
    return pd.read_csv(res / f"{key}.csv", float_precision="round_trip")


def validate_clip(seed, n, f):
    net = load(seed)
    p = five(f, net, True)
    assert p.tobytes() == np.load(f"raw/{seed}_{n}_five.npy").tobytes()
    for i in range(0, len(p), 40):
        x, a, A, R, z = [
            T(f[k][i : i + 40]) if k != "A" else T(f[k])
            for k in ("s", "a", "A", "R", "z")
        ]
        one = net(x, a, A, R, z)
        flip = net(x, a, A.mT.contiguous(), R, z)
        for u, v in zip(one, flip):
            assert t.equal(u, v)
    df = read("per_seed")
    sub = df[(df.seed == seed) & (df.name == n)]
    assert len(sub) == 32
    for row in sub.itertuples():
        start = arms.index(row.arm) * 12
        sl = slice(start, start + 12)
        late = row.window.endswith("s")
        idx = [
            180 * (int(k) - 1) + j
            for k in row.window.strip("Ps")
            for j in (range(130, 180) if late else range(50))
        ]
        valid = np.array([j for j in idx if j % 180 <= 175])
        y = f["y"][:, sl].astype(float)
        err1 = np.mean(np.square(y[idx, :, :, :11] - f["pred"][idx, sl, :, :11])) ** 0.5
        err5 = np.mean(np.square(y[valid + 4, :, :, :11] - p[valid, sl, :, :11])) ** 0.5
        mse = np.mean(np.square(y[idx, :, :, 0] - f["goal"][idx, sl]))
        rate = np.mean((abs(y[idx, :, :, 0]) > 1.04) | (f["y"][idx, sl, :, 11] > 0.65))
        close([err1, err5, mse, rate], row[-4:])
    g = read("slot_growth")
    k = f["state"][:, :12, 8].astype(int)
    delta = np.diff(k, axis=0, prepend=np.zeros_like(k[:1]))
    assert (delta >= 0).all() and (delta <= 1).all() and k.max() <= 5
    add = delta.reshape(7, 180, 12).sum(1).mean(1)
    close(
        g[(g.seed == seed) & (g.name == n)].iloc[0, 2:].astype(float),
        np.r_[add.cumsum(), add],
    )
    lp = read("latent_probe")
    for mode in ["deployed", "recalled"]:
        X = []
        Y = []
        ids = []
        for i in range(12):
            for j, (m, mu) in enumerate(worlds):
                ix = np.arange(180 * j + 130, 180 * j + 180)
                if mode == "recalled":
                    ix = ix[f["state"][ix - 1, i, 9] >= 0]
                if len(ix):
                    ids.append(i)
                    X.append([*f["z"][ix, i].astype(float).mean(0), 1])
                    Y.append(np.log([m, mu]))
        row = lp[(lp.seed == seed) & (lp.name == n) & (lp["mode"] == mode)].iloc[0]
        assert row["count"] == len(X)
        if not X:
            continue
        X, Y, ids = map(np.asarray, (X, Y, ids))
        err = []
        for i in range(12):
            train = ids != i
            err.extend(
                (Y[~train] - X[~train] @ np.linalg.pinv(X[train]) @ Y[train]) ** 2
            )
        ss = ((Y - Y.mean(0)) ** 2).sum(0)
        np.testing.assert_allclose(
            1 - np.sum(err, 0) / np.where(ss > 1e-10, ss, np.nan),
            [row.mass, row.friction],
            atol=2e-5,
            rtol=2e-5,
            equal_nan=True,
        )


def statistics():
    d = read("per_seed")
    for r in read("summary").itertuples():
        a = d[(d.name == r.name) & (d.arm == r.arm) & (d.window == r.window)]
        assert len(a) == 5
        close(a[metrics].to_numpy().mean(0), r[-4:])
    c = read("contrasts")
    assert len(c) == 60
    probs = []
    for r in c.itertuples():
        x = d[(d.name == r.name) & (d.window == r.window)].sort_values("seed")
        u, v = [x[x.arm == a][r.metric].to_numpy() for a in (r.left, r.right)]
        diff = u - r.scale * v
        m = diff.mean()
        se = np.linalg.norm(diff - m) / np.sqrt(20)
        p = 2 * stdtr(4, -abs(m / se)) if se else 1.0
        close(
            [u.mean(), v.mean(), m, m - 2.7764451052 * se, m + 2.7764451052 * se, p],
            [r.mean_left, r.mean_right, r.delta, r.lo, r.hi, r.p],
        )
        probs.append(p)
    for size in [60, 62]:
        corrected = [
            min(1, max((size - j) * p for j, p in enumerate(sorted(probs)) if p <= q))
            for q in probs
        ]
        close(corrected, c["holm" + str(size)])
    assert ((c.passed) == ((c.holm60 < 0.05) & (c.delta < 0))).all()
