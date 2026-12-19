import numpy as np, pandas as pd, json
from pathlib import Path
from scipy.stats import t

cfg = json.load(open("frozen.json"))
arms = cfg["arms"]
clean = list(cfg["suites"])[:3]
trauma = list(cfg["suites"])[3:]
fields = [
    "mse",
    "fire",
    "current",
    "alpha",
    "beta",
    "m",
    "probe_rms",
    "negative",
    "near_minus_one",
]


def series(path, u):
    with np.load(path) as d:
        hit = d["hit"].astype(bool)
        data = d["metrics"]
        diag = d["diag"]
    for group, mask in [("all", np.ones_like(hit)), ("hit", hit), ("healthy", ~hit)][
        : 1 if u in clean else 3
    ]:

        def avg(x):
            return x[..., mask].mean(-1, dtype=np.float64)

        out = np.zeros((240, 8, len(fields)))
        out[:, :, :3] = avg(data).transpose(0, 2, 1)
        out[:, :3, 3:6] = avg(diag[:, :3]).transpose(0, 2, 1)
        out[:, :3, 6] = avg(diag[:, 3] ** 2)
        out[:, :3, 7] = avg(diag[:, 0] < 0)
        out[:, :3, 8] = avg(abs(diag[:, 0] + 1) <= 0.2)
        yield group, out


def summarize():
    blocks = []
    for u, ns in cfg["suites"].items():
        for seed in range(31, 36):
            arrs = [dict(series(f"raw/{seed}_{u}_{n}.npz", u)) for n in ns]
            for g in arrs[0]:
                x = np.mean([a[g] for a in arrs], 0)
                df = pd.DataFrame(x.reshape(-1, len(fields)), columns=fields)
                df.loc[np.tile(np.arange(8) >= 3, 240), fields[3:]] = np.nan
                blocks.append(
                    df.assign(
                        suite=u,
                        group=g,
                        seed=seed,
                        arm=arms * 240,
                        step=np.arange(240).repeat(8),
                    )
                )
    full = pd.concat(blocks, ignore_index=True)
    cols = ["suite", "group", "arm"]

    def mean(df, keys):
        return df.groupby(keys)[fields].mean().reset_index()

    curves = mean(full, cols + ["step"])
    per = mean(full[full.suite.isin(clean) | (full.step >= 180)], cols + ["seed"])
    summary = mean(per, cols)
    for d in [curves, per, summary]:
        d.probe_rms = np.sqrt(d.probe_rms)
    return dict(summary=summary, per_seed=per, curves=curves, contrasts=tests(per))


def tests(df):
    tab = df.set_index(["suite", "group", "arm", "seed"]).sort_index()
    rows = []

    def add(u, a, b, groups, metrics=("mse", "fire"), ratio=1, kind="gate"):
        for g in groups.split():
            for metric in metrics:
                x, y = [tab.loc[(u, g, arms[k]), metric].values for k in [a, b]]
                diff = y * ratio - x
                se = diff.std(ddof=1) / np.sqrt(5)
                delta = diff.mean()
                r = t.ppf(0.975, 4) * se
                p = 2 * t.sf(abs(delta) / se, 4) if se else float(delta == 0)
                rows.append(
                    dict(
                        suite=u,
                        group=g,
                        metric=metric,
                        candidate=arms[a],
                        reference=arms[b],
                        kind=kind,
                        factor=ratio,
                        mean=x.mean(),
                        ref=y.mean(),
                        reduction=1 - x.mean() / y.mean() if y.mean() else np.nan,
                        benefit=delta,
                        lo=delta - r,
                        hi=delta + r,
                        p=p,
                    )
                )

    for u in clean:
        add(u, 0, 3, "all", ["fire"], 0.6)
        for b in [4, 6]:
            add(u, 0, b, "all")
    for b in [2, 4, 6]:
        add("PolarityFlip", 0, b, "all hit")
    for b in [2, 4]:
        add("JointLock", 0, b, "hit", ["fire", "current"])
        add("JointLock", 0, b, "healthy")
    for u in ["SpringSnap", "FrictionJump"]:
        add(u, 0, 4, "all hit healthy")
    for u in trauma:
        for a, b in [(0, 1), (1, 2), (1, 5)]:
            add(u, a, b, "all hit", kind="ablation")
    d = pd.DataFrame(rows).sort_values("p")
    d["holm"] = (d.p * np.arange(len(d), 0, -1)).cummax().clip(upper=1)
    d["passed"] = (d.holm < 0.05) & (d.benefit > 0)
    return d.sort_index()


if __name__ == "__main__":
    for k, v in summarize().items():
        v.to_csv(f"results/{k}.csv", index=False)
