from run_m6 import *
import pandas as pd
from scipy import stats


def extract(path):
    seed, name, kind, a, h = path.stem.split("_")
    d = dict(np.load(path))
    for g, idx in enumerate([int(a)] if kind == "A" else [0, 4, 5]):
        sl = slice(g * 12, g * 12 + 12)
        dist = np.linalg.norm(d["target"][sl] - d["xy"][:, sl], axis=2)
        s = d["s"][:, sl]
        alarm = (
            np.maximum.reduce(
                [abs(s[..., 0]) / 1.04, s[..., 11] / 0.65, abs(s[..., 12]) / 0.94]
            )
            > q
        )
        inv = d["root"][:, sl, 2, 2] <= 0
        if kind == "A":
            net = (1.2 - dist[-1]) * 1000
            speed = net / 12
            risk = alarm.mean((0, 2))
        else:
            net = (dist[499] - dist[-1]) * 1000
            speed = net / 4
            risk = alarm[500:, np.arange(12), d["j"]].mean(0)
            inv = inv[500:]
        yield dict(
            seed=int(seed),
            machine=name,
            test=kind,
            arm=arms[idx],
            speed=speed.mean(),
            net=net.mean(),
            inverted=inv.mean(),
            red=risk.mean(),
            peak_mm=d["depth"][:, sl].max() * 1000,
        )


keys = ["test", "machine", "arm"]


def contrasts(df):
    rows = []
    for (test, name), g in df.groupby(keys[:2]):
        for arm in arms[1:4] if test == "A" else arms[4:]:
            for metric in ["speed"] if test == "A" else ["speed", "red"]:
                v = g.pivot(index="seed", columns="arm", values=metric)
                x = v[arms[0]] - v[arm]
                m = x.mean()
                margin = stats.t.ppf(0.975, 4) * stats.sem(x)
                p = stats.ttest_1samp(x, 0).pvalue if x.std() else float(m == 0)
                rows.append([test, name, arm, metric, m, m - margin, m + margin, p])
    f = pd.DataFrame(
        rows, columns="test machine control metric diff lo hi p".split()
    ).sort_values("p")
    assert len(f) == 28
    f["holm"] = (f.p * np.arange(28, 0, -1)).cummax().clip(upper=1)
    f["win"] = (f.holm < 0.05) & (f["diff"] * np.where(f.metric == "red", -1, 1) > 0)
    return f


def calculate():
    df = pd.DataFrame(
        [r for p in sorted(Path("raw").glob("*.npz")) for r in extract(p)]
    )
    assert len(df) == 140
    summary = (
        df.groupby(keys).mean(numeric_only=True).drop(columns="seed").reset_index()
    )
    summary.peak_mm = df.groupby(keys).peak_mm.max().values
    return dict(per_seed=df, summary=summary, contrasts=contrasts(df))


if __name__ == "__main__":
    for k, v in calculate().items():
        v.to_csv(f"results/{k}.csv", index=False)
