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


def labels(s):
    return (
        (abs(s[..., 7]) >= np.float32(0.72))
        | (abs(s[..., 0]) >= 1.5)
        | (s[..., 6] >= np.float32(1.1))
    )


def auc(y, p):
    m = y.sum()
    return (rankdata(p)[y.ravel()].sum() - m * (m + 1) / 2) / (m * (y.size - m))


def readcase(name, k, seed):
    with np.load(f"raw/{name}.npz") as env:
        S = env["s"]
        hit = env["hit"] == 1
    s = S[1:]
    with np.load(f"raw/{name}_{seed}_{k}.npz") as pred:
        p, r, o, m = [pred[j] for j in "prom"]
    y = labels(s)
    b = r >= 0.5
    d = dict(
        one=np.mean((p.astype(float) - s) ** 2) ** 0.5,
        ten=np.mean((o.astype(float) - S[10::10]) ** 2) ** 0.5,
        auc=auc(y, r),
        f1=2 * (b & y).sum() / (b.sum() + y.sum()),
    )
    c = {}
    rec = {}
    sq = ((p.astype(float) - s) ** 2).mean(-1)
    for prefix, z in [("", sq.mean(-1)), ("hit_", sq[:, hit])]:
        pre = z[50:100].mean(0)
        times = np.vstack([z[100:] <= 2.25 * pre, np.ones(64)]).argmax(0)
        rec[prefix + "rec"] = times
        for key, v in dict(
            first16=z[:16], last16=z[-16:], pre=pre, at50=z[150], late=z[150:]
        ).items():
            d[prefix + key] = v.mean() ** 0.5
        d[prefix + "rec"] = np.median(times)
        c[prefix + "error"] = z.mean(1) ** 0.5
        if k == "Mod":
            v = m[:, hit] if prefix else m
            for key, series in [("m", v), ("eta", 0.05 + (cfg["best"][0] - 0.05) * v)]:
                x = series.reshape(200, -1).mean(1, dtype=float)
                c[prefix + key] = x
                for period, w in [
                    ("pre", x[50:100]),
                    ("acute", x[100:116]),
                    ("late", x[150:]),
                ]:
                    d[prefix + key + "_" + period] = w.mean()
    return d, c, rec


C = Path("../b1c_residual_fastweights/results")
refs = ["PriorN", "PriorR", "NoZ", "RLS", "BP"]
arms = ["Mod", "Logit"]
seeds = cfg["seeds"]


def run():
    rows = []
    curves = []

    def add(name, d, c):
        rows.append(dict(suite=name, model=k, seed=seed, **d))
        curves.append(
            pd.DataFrame(dict(suite=name, model=k, seed=seed, t=np.arange(200), **c))
        )

    for g, names in groups.items():
        for k in arms + (["Frozen"] if g in faults else []):
            for seed in seeds:
                blocks = [readcase(n, k, seed) for n in names]
                for name, (d, c, _) in zip(names, blocks):
                    add(name, d, c)
                avg = lambda i: {
                    key: np.mean([v[i][key] for v in blocks], 0) for key in blocks[0][i]
                }
                d = avg(0)
                for key in blocks[0][2]:
                    d[key] = np.median(np.concatenate([v[2][key] for v in blocks]))
                add(g, d, avg(1))
    raw = (
        pd.DataFrame(rows)
        .melt(id_vars=["suite", "model", "seed"], var_name="metric")
        .dropna()
    )
    old = pd.read_csv(C / "per_seed.csv")
    old = old[
        old.model.isin(refs) & (old.against == "self") & old.metric.isin(raw.metric)
    ]
    raw = pd.concat([raw, old[raw.columns]], ignore_index=True)
    history = pd.read_csv(C / "curves.csv")
    curves.append(
        history[history.model.isin(refs) & (history.t < 200)][
            ["suite", "model", "seed", "t", "error", "hit_error"]
        ]
    )
    raw["against"] = "self"
    tab = raw.pivot(
        index=["suite", "metric", "seed"], columns="model", values="value"
    ).sort_index()
    gains = []
    for g in groups:
        injured = g in faults
        for k in arms[:1] if injured else arms:
            for m in (
                ["at50", "late", "hit_at50", "hit_late"]
                if injured
                else ["one", "ten", "auc", "f1"]
            ):
                v = tab.loc[(g, m)]
                for ref in (
                    ["Frozen", "PriorN", "PriorR", "NoZ", "RLS"]
                    if injured
                    else ["NoZ", "PriorN"]
                ):
                    delta = v[k] - v[ref] if m in ("auc", "f1") else 1 - v[k] / v[ref]
                    for seed, x in delta.items():
                        gains.append(
                            dict(
                                suite=g,
                                metric=m,
                                seed=seed,
                                model=k,
                                against=ref,
                                value=x,
                            )
                        )
    full = pd.concat([raw, pd.DataFrame(gains)], ignore_index=True)
    assert np.isfinite(full.value).all()
    agg = (
        full.groupby(["suite", "model", "metric", "against"])
        .value.agg(["mean", "std", "size"])
        .reset_index()
    )
    assert (agg["size"] == 5).all()
    se = agg["std"] / np.sqrt(5)
    agg["lo"] = agg["mean"] - t.ppf(0.975, 4) * se
    agg["hi"] = agg["mean"] + t.ppf(0.975, 4) * se
    for k, inj, n in [("Mod", True, 80), ("Mod", False, 24), ("Logit", False, 24)]:
        i = agg[
            (agg.model == k) & (agg.against != "self") & (agg.suite.isin(faults) == inj)
        ].index
        assert len(i) == n
        agg.loc[i, "p"] = 2 * t.sf(abs(agg.loc[i, "mean"]) / se[i], 4)
        ix = agg.loc[i, "p"].sort_values().index
        agg.loc[ix, "holm"] = np.minimum(
            1, np.maximum.accumulate(agg.loc[ix, "p"].values * np.arange(n, 0, -1))
        )
    return dict(summary=agg, per_seed=full, curves=pd.concat(curves, ignore_index=True))


if __name__ == "__main__":
    for name, v in run().items():
        v.to_csv("results/" + name + ".csv", index=False)
