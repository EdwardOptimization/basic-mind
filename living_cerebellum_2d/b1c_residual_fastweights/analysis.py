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


def mmap_w(path):
    import zipfile

    with zipfile.ZipFile(path) as z, open(path, "rb") as f:
        info = z.getinfo("w.npy")
        assert info.compress_type == zipfile.ZIP_STORED
        f.seek(info.header_offset + 26)
        lengths = np.frombuffer(f.read(4), dtype="<u2")
        f.seek(int(lengths.sum()), 1)
        assert np.lib.format.read_magic(f) == (1, 0)
        shape, order, dtype = np.lib.format.read_array_header_1_0(f)
        assert not order and dtype == np.float32
        return np.memmap(path, mode="r", dtype=dtype, offset=f.tell(), shape=shape)


def labels(s):
    return (
        (abs(s[..., 7]) >= np.float32(0.72))
        | (abs(s[..., 0]) >= 1.5)
        | (s[..., 6] >= np.float32(1.1))
    )


def auc(y, p):
    m = y.sum()
    return (rankdata(p)[y.ravel()].sum() - m * (m + 1) / 2) / (m * (y.size - m))


home = Path("../b1b_homeostatic_fastz/results/per_seed.csv")
seeds = cfg["seeds"]
arms = ["PriorN", "PriorR"]
refs = ["Identity", "NoZ", "RLS", "BP"]


def readcase(name, k, seed):
    with np.load(f"raw/{name}.npz") as env:
        S = env["s"]
        hit = env["hit"] == 1
    s = S[1:]
    if k == "Identity":
        p, r, o = S[:-1], np.zeros(s.shape[:-1]), S[:-1:10]
    else:
        with np.load(f"raw/{name}_{seed}_{k}.npz") as pred:
            p, r, o = [pred[i] for i in "pro"]
            if k not in refs:
                W = mmap_w(f"raw/{name}_{seed}_{k}.npz").reshape(201, -1, 162)
                norm = np.sqrt(np.einsum("ijk,ijk->ij", W, W, dtype=float))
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
        c[prefix + "error"] = np.r_[z.mean(1) ** 0.5, np.nan]
    if k not in refs:
        c["norm"] = norm.mean(1)
        c["p99"] = np.percentile(norm, 99, axis=1)
        d["drift"] = np.polyfit(np.arange(201), c["norm"], 1)[0]
        for j in (16, 100, 200):
            for key in ["norm", "p99"]:
                d[key + str(j)] = c[key][j]
    return d, c, rec


def run():
    rows = []
    curves = []

    def add(name, d, c):
        rows.append(dict(suite=name, model=k, seed=seed, **d))
        curves.append(
            pd.DataFrame(dict(suite=name, model=k, seed=seed, t=np.arange(201), **c))
        )

    for g, names in groups.items():
        for k in refs + arms + (["FrozenN", "FrozenR"] if g in faults else []):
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
    h = pd.read_csv(home)
    raw = pd.concat(
        [raw, h[(h.model == "Homeo") & ~h.metric.str.startswith("gain_")][raw.columns]]
    )
    raw["against"] = "self"
    raw["main"] = False
    gains = []
    tab = raw.pivot(index=["suite", "metric", "seed"], columns="model", values="value")
    tab = tab.sort_index()
    for g in groups:
        for k in arms:
            frozen = "Frozen" + k[-1]
            for m in (
                ["at50", "late", "hit_at50", "hit_late"]
                if g in faults
                else ["one", "ten", "auc", "f1"]
            ):
                v = tab.loc[(g, m)]
                for ref in (
                    ["RLS", "NoZ", "BP", "Homeo"]
                    + ([frozen] if g in faults else [])
                    + (["PriorR"] if k == "PriorN" else [])
                ):
                    main = (
                        (ref == frozen and not m.startswith("hit"))
                        if g in faults
                        else (
                            ref in ("RLS", "NoZ")
                            and (m == "auc" or (g != "InDist" and m in ["one", "ten"]))
                        )
                    )
                    delta = v[k] - v[ref] if m in ("auc", "f1") else 1 - v[k] / v[ref]
                    for seed, x in delta.items():
                        gains.append(
                            dict(
                                suite=g,
                                metric=m,
                                seed=seed,
                                model=k,
                                against=ref,
                                main=main,
                                value=x,
                            )
                        )
    full = pd.concat([raw, pd.DataFrame(gains)], ignore_index=True)
    assert np.isfinite(full.value).all()
    agg = (
        full.groupby(["suite", "model", "metric", "against", "main"])
        .value.agg(["mean", "median", "std", "size"])
        .reset_index()
    )
    assert (agg["size"] == 5).all()
    se = agg["std"] / np.sqrt(5)
    agg["lo"] = agg["mean"] - t.ppf(0.975, 4) * se
    agg["hi"] = agg["mean"] + t.ppf(0.975, 4) * se
    for k in arms:
        i = agg[agg.main & (agg.model == k)].index
        assert len(i) == 22
        agg.loc[i, "p"] = 2 * t.sf(abs(agg.loc[i, "mean"]) / se[i], 4)
        ix = agg.loc[i, "p"].sort_values().index
        agg.loc[ix, "holm"] = np.minimum(
            1, np.maximum.accumulate(agg.loc[ix, "p"].values * np.arange(22, 0, -1))
        )
    return {"summary": agg, "per_seed": full, "curves": pd.concat(curves)}


if __name__ == "__main__":
    for name, v in run().items():
        v.to_csv("results/" + name + ".csv", index=False)
