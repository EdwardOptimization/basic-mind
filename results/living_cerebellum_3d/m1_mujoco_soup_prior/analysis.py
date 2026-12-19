import numpy as np, pandas as pd, json
from pathlib import Path
from scipy import stats
from soup_3d import zoo, tiny

arms = [
    "NoReflex-PD",
    "Pure-Reflex-PD",
    "Online-RLS-MPC",
    "SymNorm3D-NoZ-MPC",
    "SymNorm3D-Causal",
    "Frozen-Causal",
]
nets = ["SymNorm-3D", "DirSum-3D", "Online-RLS-3D"]
seeds = range(31, 36)
walk = ["Snake6", "Quad8", "Hex12"]
q = json.loads(Path("physics.json").read_text())["q"]
root = Path(".")


def load(seed, name, tag):
    p = Path(f"raw/{seed}_{name}_{tag}.npz")
    return np.load(root / p if (root / p).exists() else p)


def ratio(x):
    return (
        np.maximum.reduce(
            [abs(x[..., 0]) / 1.04, x[..., 11] / 0.65, abs(x[..., 12]) / 0.94]
        )
        / q
    )


def err(y, p):
    y = y.astype(float).reshape(-1, 13)
    return np.sqrt(np.mean((y - p.reshape(-1, 13)) ** 2) / y.var(0).mean())


def score(y, p):
    y = y.ravel()
    p = p.ravel()
    n = y.sum()
    auc = (stats.rankdata(p)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
    return auc, 2 * ((p >= 0.5) & y).sum() / (n + (p >= 0.5).sum())


def curves(seed, name, flip):
    d = load(seed, name, flip)
    x = d["trace"]
    if flip:
        x = x[:, :, np.arange(16), d["hit"]][..., None, :]
    return np.stack(
        [
            (x[..., 13] - x[..., 29]) ** 2,
            ratio(x[..., 13:26]) > 1,
            0.02 * np.maximum(0, ratio(x[..., 13:26]) - 1),
            x[..., 30],
        ],
        -1,
    ).mean((2, 3), dtype=float)


def measures():
    rows = []

    def add(phase, name, model, **kw):
        for metric, value in kw.items():
            rows.append([seed, phase, name, model, metric, value])

    for seed in seeds:
        for name in zoo:
            d = dict(load(seed, name, "open"))
            y = d["S"][:, 1:]
            for k, net in enumerate(nets):
                for rev in range(1 + int(name in walk[:2] and k < 2)):
                    idx = f"{k}{rev}"
                    p, v = d["p" + idx], d["v" + idx]
                    auc, f1 = score(ratio(y) > 1, p[..., 13])
                    add(
                        "reverse" if rev else "open",
                        name,
                        net,
                        n1=err(y, p[..., :13]),
                        n10=err(y[:, 9::10], v),
                        auc=auc,
                        f1=f1,
                    )
                    if rev:
                        add(
                            "reverse",
                            name,
                            net,
                            maxdiff=max(
                                abs(p - d[f"p{k}0"]).max(), abs(v - d[f"v{k}0"]).max()
                            ),
                        )
        for name in walk:
            for flip in range(1 + (name != "Hex12")):
                c = curves(seed, name, flip)[150 * flip :]
                for j, model in enumerate(arms[: c.shape[1]]):
                    mse, rate, area, alpha = c[:, j].mean(0)
                    add(
                        "hit" if flip else "track",
                        name,
                        model,
                        mse=mse,
                        rate=rate,
                        area=area * len(c),
                    )
    df = pd.DataFrame(
        rows, columns=["seed", "phase", "body", "model", "metric", "value"]
    )
    small = df[df.body.isin(tiny)].copy()
    small.body = "InDist-3D"
    return pd.concat(
        [df, small.groupby(list(df.columns[:-1]), as_index=False).mean()],
        ignore_index=True,
    )


def contrasts(df):
    x = df.set_index(["phase", "body", "model", "metric", "seed"]).sort_index().value
    rows = []

    def compare(g, phase, m, a, b, cut=0):
        base = x[phase, name, a, m].values
        cand = x["reverse" if m == "n10" and a == b else phase, name, b, m].values
        d = (base - cand) * (-1 if m == "auc" or a == b else 1)
        se = stats.sem(d)
        w = stats.t.ppf(0.975, 4) * se
        p = stats.ttest_1samp(d, 0).pvalue if se else float(d.mean() == 0)
        rows.append(
            [
                g,
                name,
                m,
                a,
                b,
                base.mean(),
                cand.mean(),
                d.mean(),
                d.mean() / base.mean() if base.mean() else 0,
                d.mean() - w,
                d.mean() + w,
                p,
                cut,
            ]
        )

    for name in zoo[3:]:
        compare(1, "open", "n10", nets[2], nets[0], 0.3)
        compare(1, "open", "auc", nets[2], nets[0])
    for name in walk[:2]:
        compare(1, "open", "n10", nets[1], nets[1])
    for name in walk:
        compare(2, "track", "area", arms[0], arms[1])
        compare(2, "track", "mse", arms[1], arms[4])
        compare(2, "track", "rate", arms[1], arms[4], 0.4)
    for name in walk[:2]:
        for arm in [arms[5], arms[3]]:
            for m in ["mse", "rate"]:
                compare(3, "hit", m, arm, arms[4])
    c = pd.DataFrame(
        rows,
        columns="gate body metric base candidate ref val effect relative lo hi p cutoff".split(),
    )
    assert len(c) == 27
    order = np.argsort(c.p.values)
    c.loc[order, "holm"] = np.minimum(
        1, np.maximum.accumulate(c.p.values[order] * np.arange(27, 0, -1))
    )
    c["ok"] = (
        (c.holm < 0.05)
        & (c.effect > 0)
        & (c.relative >= c.cutoff)
        & ((c.metric != "auc") | (c.val >= 0.9))
    )
    return c


def main():
    df = measures()
    summary = (
        df.groupby(["phase", "body", "model", "metric"])
        .value.agg(["mean", "sem"])
        .reset_index()
    )
    summary["lo"] = summary["mean"] - stats.t.ppf(0.975, 4) * summary["sem"]
    summary["hi"] = 2 * summary["mean"] - summary.lo
    c = contrasts(df)
    gates = c.groupby("gate").ok.all().tolist()
    diff = df[(df.model == nets[0]) & (df.metric == "maxdiff")].value.max()
    gates[0] = bool(gates[0] and diff < 1e-5)
    logs = [json.loads(Path(f"raw/{s}_audit.json").read_text()) for s in seeds]
    audit = dict(
        gates=gates,
        maxdiff=diff,
        peak=max(
            [a["peak"] for a in logs]
            + [
                json.loads(Path(f"raw/{s}_train.json").read_text())["peak"]
                for s in seeds
            ]
        ),
        **{k: sum(a[k] for a in logs) for k in ["backward", "grad", "nonfinite"]},
    )
    (root / "results/audit.json").write_text(json.dumps(audit, indent=2))
    for key, f in zip(["per_seed", "summary", "contrasts"], [df, summary, c]):
        assert np.isfinite(f.select_dtypes("number")).all().all()
        f.to_csv(root / "results" / (key + ".csv"), index=False)
    print(audit)


if __name__ == "__main__":
    main()
    root = Path("supplement")
    main()
