from run_m5 import *
import pandas as pd
from scipy import stats

seeds = range(31, 36)
res = Path("results")
windows = {
    "P2s": [2],
    "P3s": [3],
    "P456": [4, 5, 6],
    "P5": [5],
    "P6": [6],
    "P7s": [7],
    "P2": [2],
    "P3": [3],
}
metrics = ["one", "five", "tracking", "red"]


@t.no_grad()
def five(f, net, reverse=False):
    ans = []
    for start in range(0, 1256, 32):
        end = min(start + 32, 1256)
        x, R, z = [T(f[k][start:end]) for k in ["s", "R", "z"]]
        A = T(f["A"])
        if reverse:
            A = A.mT.contiguous()
        for i in range(5):
            p, _ = net(x, T(f["a"][start + i : end + i]), A, R, z)
            R = advance(R, x, p)
            x = p
        ans.append(x.cpu().numpy())
    return np.concatenate(ans)


def latent(f):
    z = f["z"][:, :12].astype(float).reshape(7, 180, 12, 4)[:, -50:].mean(1)
    # Decisions at t determine the code at t+1
    active = np.vstack([np.full((1, 12), -1), f["state"][:-1, :12, 9]]).reshape(
        7, 180, 12
    )[:, -50:]
    used = active >= 0
    avg = (
        f["z"][:, :12].astype(float).reshape(7, 180, 12, 4)[:, -50:] * used[..., None]
    ).sum(1) / used.sum(1).clip(1)[..., None]
    return [("deployed", z, np.ones_like(used[:, 0])), ("recalled", avg, used.any(1))]


def probe(x, mask):
    y = np.broadcast_to(np.log(worlds)[:, None], (7, 12, 2))
    X = np.concatenate([x, np.ones_like(x[..., :1])], -1)
    pred = np.zeros_like(y)
    for i in range(12):
        train = mask.copy()
        train[:, i] = False
        if train.sum() < 5:
            return [np.nan, np.nan]
        pred[:, i] = X[:, i] @ np.linalg.lstsq(X[train], y[train], rcond=None)[0]
    total = ((y[mask] - y[mask].mean(0)) ** 2).sum(0)
    return 1 - ((pred[mask] - y[mask]) ** 2).sum(0) / np.where(
        total > 1e-10, total, np.nan
    )


def series(f, p):
    def mse(a, b):
        return ((a[..., :11].astype(float) - b[..., :11]) ** 2).mean((-1, -2))

    e = mse(f["pred"], f["y"])
    e5 = np.zeros_like(e)
    e5[:-4] = mse(p, f["y"][4:])
    q = f["y"][..., 0].astype(float)
    return np.stack(
        [
            e,
            e5,
            ((q - f["goal"]) ** 2).mean(-1),
            ((abs(q) > 1.04) | (f["y"][..., 11] > 0.65)).mean(-1),
        ],
        -1,
    ).reshape(1260, 4, 12, 4)


def contrasts(df):
    rows = []
    for n in names:
        for w, mm, left, rights in [
            ("P2s", metrics[:2], 1, [3]),
            ("P3s", metrics[:2], 1, [3]),
            *[(w, metrics[:2], 0, [1, 2, 3]) for w in ["P456", "P5", "P6"]],
            ("P456", metrics[2:], 0, [1, 2, 3]),
            ("P7s", ["one"], 0, [1, 3]),
        ]:
            for m in mm:
                vals = df[(df.name == n) & (df.window == w)].pivot(
                    index="seed", columns="arm", values=m
                )
                for r in rights:
                    scale = 1.05 if w == "P7s" and r == 1 else 1
                    a, b = vals[arms[left]], vals[arms[r]]
                    d = a - scale * b
                    e = stats.sem(d) * stats.t.ppf(0.975, 4)
                    p = stats.ttest_rel(a, scale * b).pvalue if e else 1.0
                    rows.append(
                        [
                            n,
                            w,
                            m,
                            arms[left],
                            arms[r],
                            scale,
                            a.mean(),
                            b.mean(),
                            d.mean(),
                            d.mean() - e,
                            d.mean() + e,
                            p,
                        ]
                    )
    c = pd.DataFrame(
        rows,
        columns="name window metric left right scale mean_left mean_right delta lo hi p".split(),
    ).sort_values("p", kind="stable")
    assert len(c) == 60
    for size in [60, 62]:
        c[f"holm{size}"] = (c.p * (size - np.arange(len(c)))).cummax().clip(upper=1)
    c["passed"] = (c.holm60 < 0.05) & (c.delta < 0)
    return c


def main():
    rows = []
    growth = []
    probes = []
    for seed in seeds:
        net = load(seed)
        for n in names:
            f = dict(np.load(f"raw/{seed}_{n}.npz"))
            p = five(f, net)
            np.save(f"raw/{seed}_{n}_five.npy", p)
            d = series(f, p)
            K = f["state"][:, :12, 8]
            ends = K[179::180].astype(float).mean(1)
            growth.append([seed, n, *ends, *np.diff(ends, prepend=0)])
            for mode, x, mask in latent(f):
                probes.append([seed, n, mode, mask.sum(), *probe(x, mask)])
            for w, ph in windows.items():
                idx = np.concatenate(
                    [
                        np.arange(
                            (j - 1) * 180 + (130 if w.endswith("s") else 0),
                            (j - 1) * 180 + (180 if w.endswith("s") else 50),
                        )
                        for j in ph
                    ]
                )
                v = d[idx].mean((0, 2))
                v[:, 0] = np.sqrt(v[:, 0])
                v[:, 1] = np.sqrt(d[idx[idx % 180 < 176], :, :, 1].mean((0, 2)))
                for a, value in zip(arms, v):
                    rows.append([seed, n, w, a, *value])
    df = pd.DataFrame(rows, columns=["seed", "name", "window", "arm", *metrics])
    tables = dict(
        per_seed=df,
        summary=df.groupby(["name", "window", "arm"])[metrics].mean().reset_index(),
        contrasts=contrasts(df),
        slot_growth=pd.DataFrame(
            growth,
            columns=["seed", "name"]
            + [f"{m}{i}" for m in ["K", "add"] for i in range(1, 8)],
        ),
        latent_probe=pd.DataFrame(
            probes, columns="seed name mode count mass friction".split()
        ),
    )
    for key, v in tables.items():
        v.to_csv(res / f"{key}.csv", index=False)


if __name__ == "__main__":
    main()
