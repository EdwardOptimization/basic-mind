from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

cfg = json.load(open("frozen.json"))
faults = ["JointLock", "SpringSnap", "PolarityFlip", "FrictionJump"]
groups = {
    "InDist": ["C2", "C3", "C4"],
    "Scale": ["C6", "C8", "C10"],
    "Topo": ["Y", "Limbs"],
    **{f: [f + "3", f + "6"] for f in faults},
}
models = ["Fast", "NoZ", "Hop1", "RLS", "BP"]


def labels(s):
    return (
        (abs(s[..., 7]) >= np.float32(0.72))
        | (abs(s[..., 0]) >= 1.5)
        | (s[..., 6] >= np.float32(1.1))
    )


def auc(y, p):
    m = y.sum()
    return (rankdata(p)[y.ravel()].sum() - m * (m + 1) / 2) / (m * (y.size - m))


def metrics(name, k, seed):
    with (
        np.load("raw/" + name + ".npz") as env,
        np.load(f"raw/{name}_{seed}_{k}.npz") as pred,
    ):
        s = env["s"][1:]
        y = labels(s)
        p = pred["r"]
        b = p >= 0.5
        sq = (pred["p"].astype(float) - s) ** 2
        trace = sq.mean((2, 3))
        base = trace[50:100].mean(0)
        rec = np.vstack([trace[100:] <= 2.25 * base, np.ones(64)]).argmax(0)
        d = dict(
            first16=trace[:16].mean() ** 0.5,
            last16=trace[-16:].mean() ** 0.5,
            one=sq.mean() ** 0.5,
            ten=np.mean((pred["o"].astype(float) - s[9::10]) ** 2) ** 0.5,
            auc=auc(y, p),
            f1=2 * (y & b).sum() / (y.sum() + b.sum()),
            rate=y.mean(),
            pre=base.mean() ** 0.5,
            at50=trace[150].mean() ** 0.5,
            late=trace[150:].mean() ** 0.5,
            rec=np.median(rec),
        )
        curve = {"error": trace.mean(1) ** 0.5}
        if "z" in pred:
            z = pred["z"].astype(float)
            norm = np.linalg.norm(z, axis=-1)
            walls = np.abs(z) == 10
            means = norm.mean((1, 2))
            d.update(
                norm=means.mean(),
                z16=means[16],
                z200=means[200],
                p99=np.quantile(norm, 0.99),
                wall=walls.mean(),
                drift=np.polyfit(np.arange(201), means, 1)[0],
                dz=np.linalg.norm(np.diff(z, axis=0), axis=-1).mean(),
            )
            curve.update(norm=means[:-1], wall=walls[:-1].mean((1, 2, 3)))
        return d, curve, rec


def comparison(df):
    for g in groups:
        sub = df[df.suite == g]
        for metric in ["at50", "late"] if g in faults else ["one", "ten", "auc", "f1"]:
            tab = sub.pivot(index="seed", columns="model", values=metric)
            for k in tab.columns:
                if k == "Fast":
                    continue
                main = (
                    k == "Frozen"
                    if g in faults
                    else k in ["NoZ", "RLS"]
                    and (metric == "auc" or g != "InDist" and metric != "f1")
                )
                delta = (
                    tab.Fast - tab[k]
                    if metric in ["auc", "f1"]
                    else 1 - tab.Fast / tab[k]
                )
                for i, x in delta.items():
                    yield (g, k, metric, i, x, main)


def summarize(df):
    keys = ["suite", "model", "metric", "main"]
    agg = df.groupby(keys).value.agg(["mean", "std", "size"]).reset_index()
    assert (agg["size"] == 5).all()
    se = agg["std"] / np.sqrt(5)
    agg["lo"] = agg["mean"] - t.ppf(0.975, 4) * se
    agg["hi"] = agg["mean"] + t.ppf(0.975, 4) * se
    agg["p"] = np.nan
    a = agg[agg.main].index
    assert len(a) == 22
    agg.loc[a, "p"] = 2 * t.sf(abs(agg.loc[a, "mean"]) / se[a], 4)
    idx = agg.loc[a, "p"].sort_values().index
    agg.loc[idx, "holm"] = np.minimum(
        1, np.maximum.accumulate(agg.loc[idx, "p"].values * np.arange(22, 0, -1))
    )
    return agg


def run():
    rows = []
    curves = []
    for g, names in groups.items():
        for k in models + (["Frozen"] if g in faults else []):
            for seed in cfg["seeds"]:
                ds = []
                cs = []
                rs = []
                for name in names:
                    d, c, r = metrics(name, k, seed)
                    ds.append(d)
                    cs.append(c)
                    rs.extend(r)
                    rows.append(dict(suite=name, seed=seed, model=k, **d))
                    curves.append(
                        pd.DataFrame(
                            dict(suite=name, seed=seed, model=k, t=np.arange(200), **c)
                        )
                    )
                avg = {key: np.mean([v[key] for v in ds]) for key in d}
                avg["rec"] = np.median(rs)
                rows.append(dict(suite=g, seed=seed, model=k, **avg))
                curves.append(
                    pd.DataFrame(
                        dict(
                            suite=g,
                            seed=seed,
                            model=k,
                            t=np.arange(200),
                            **{key: np.mean([v[key] for v in cs], 0) for key in c},
                        )
                    )
                )
    df = pd.DataFrame(rows)
    paired = pd.DataFrame(
        comparison(df), columns=["suite", "model", "metric", "seed", "value", "main"]
    )
    paired["metric"] = "gain_" + paired.metric
    raw = df.melt(id_vars=["suite", "model", "seed"], var_name="metric").dropna()
    raw["main"] = False
    full = pd.concat([raw, paired], ignore_index=True)
    full.to_csv("results/per_seed.csv", index=False)
    summarize(full).to_csv("results/summary.csv", index=False)
    pd.concat(curves).to_csv("results/curves.csv", index=False)
    log = [json.loads(s) for s in open("raw/events.jsonl")]
    tests = [r for r in log if "case" in r]
    a = dict(
        **log[0],
        peak_bytes=log[-1]["peak"],
        train=len([r for r in log if "fit" in r]),
        cases=len(tests),
        nonfinite=sum(not e["finite"] for e in tests),
        forbidden=sum(sum(e["calls"].values()) for e in tests if e["kind"] != "BP"),
        bp_backward=sum(
            e["calls"]["Tensor.backward"] for e in tests if e["kind"] == "BP"
        ),
        frozen_pairs=sum(e["kind"] == "Frozen" for e in tests),
        leaks=sum(
            e["key"] in cfg["test"].values() or e["n"] > 4 for e in log if "train" in e
        ),
        min_height=min(e["y"] for e in log if "test" in e),
        max_lift=max(e["lift"] for e in log if "test" in e),
    )
    json.dump(a, open("results/audit.json", "w"), indent=1)


if __name__ == "__main__":
    run()
