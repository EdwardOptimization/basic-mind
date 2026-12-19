from pathlib import Path
import numpy as np, pandas as pd, json
from scipy.stats import t

names = ["Snake6", "Quad8"]
arms = ["GrowingSlots-Kin", "Frozen-Slots-Kin", "WorkingMem-Kin", "StaticPrior-NoZ"]
q = json.load(open("physics_check.json"))["q"]


def read(name, seed):
    d = dict(np.load(f"raw/{seed}_{name}.npz"))
    s = d["obs"].astype(float)
    d["mse"] = ((s[..., 0] - d["target"]) ** 2).mean(2)
    d["sq"] = ((s[..., :11] - d["pred"]) ** 2).mean((2, 3))
    d["red"] = (
        np.maximum.reduce(
            [abs(s[..., 0]) / 1.04, s[..., 11] / 0.65, abs(s[..., 12]) / 0.94]
        )
        > q
    ).mean(2)
    return d


def tables():
    rows = []
    growth = []
    for name in names:
        for seed in range(31, 36):
            d = read(name, seed)
            k = d["K"][:, :12]
            ends = k[179::180]
            inc = np.diff(ends, axis=0, prepend=np.zeros_like(ends[:1]))
            growth.append(
                [
                    name,
                    seed,
                    *inc.mean(1),
                    ends[5].mean(),
                    inc[1:3].sum(0).mean(),
                    inc[3:6].sum(0).mean(),
                    inc[3:6].mean(),
                ]
            )
            for j, arm in enumerate(arms):
                a = slice(j * 12, j * 12 + 12)
                for p in [1, 2, 3, 4, 5, 6, 7, 456, 70]:
                    ii = (
                        np.concatenate(
                            [
                                np.arange(50) + 180 * (i - 1)
                                for i in ([4, 5, 6] if p == 456 else [p])
                            ]
                        )
                        if p != 70
                        else np.arange(1210, 1260)
                    )
                    hit = lat = success = np.nan
                    if j < 2 and p in (4, 5, 6, 456):
                        active = d["active"][ii, a]
                        ok = active == 0
                        for h in (2, 3):
                            sel = ii // 180 == h + 1
                            low = d["K"][180 * (h - 1) - 1, a]
                            high = d["K"][180 * h - 1, a]
                            ok[sel] = (active[sel] > low) & (active[sel] <= high)
                        ok = ok.reshape(-1, 50, 12)
                        hit = ok.mean()
                        success = ok.any(1).mean()
                        lat = np.where(ok.any(1), 1 + ok.argmax(1), 51).mean()
                    rows.append(
                        [
                            name,
                            seed,
                            arm,
                            p,
                            np.sqrt(d["sq"][ii, a].mean()),
                            d["mse"][ii, a].mean(),
                            d["red"][ii, a].mean(),
                            hit,
                            success,
                            lat,
                            np.sqrt(d["prior"][ii, a].mean()),
                            np.sqrt(d["aux"][ii, a].mean()),
                        ]
                    )
    ps = pd.DataFrame(
        rows,
        columns="body seed arm phase NRMSE MSE red hit ever first prior observedTorque".split(),
    )
    gr = pd.DataFrame(
        growth,
        columns="body seed P1 P2 P3 P4 P5 P6 P7 K6 new revisit falseRate".split(),
    )
    sm = (
        ps.drop(columns="seed").groupby(["body", "arm", "phase"], as_index=False).mean()
    )
    co = []
    for name in names:
        for metric, phases in [("NRMSE", [456, 4, 5, 6]), ("MSE", [456, 4, 5, 6, 70])]:
            for p in phases:
                for j in [3, 2] if p == 70 else [1, 2]:
                    r = ps[(ps.body == name) & (ps.phase == p)].pivot(
                        index="seed", columns="arm", values=metric
                    )
                    x, y = r[arms[0]], r[arms[j]]
                    margin = 0.025 if p == 70 and j == 2 else 0
                    diff = x - y
                    mean = diff.mean()
                    se = diff.std(ddof=1) / np.sqrt(5)
                    pad = t.ppf(0.975, 4) * se
                    prob = 2 * t.sf(abs((mean - margin) / se), 4) if se > 1e-15 else 1.0
                    co.append(
                        [
                            name,
                            metric,
                            p,
                            arms[j],
                            x.mean(),
                            y.mean(),
                            mean,
                            mean - pad,
                            mean + pad,
                            margin,
                            prob,
                        ]
                    )
    c = pd.DataFrame(
        co, columns="body metric phase control G C diff lo hi margin p".split()
    )
    idx = c.p.argsort()
    c.loc[idx, "Holm"] = np.minimum(
        1, np.maximum.accumulate(c.p.to_numpy()[idx] * np.arange(len(idx), 0, -1))
    )
    c["passTest"] = (
        (c.Holm < 0.05)
        & (c.hi < c.margin)
        & ((c.control != arms[3]) | (c.G <= 0.8 * c.C))
    )
    return dict(summary=sm, per_seed=ps, contrasts=c, slot_growth=gr)


if __name__ == "__main__":
    for k, v in tables().items():
        v.to_csv("results/" + k + ".csv", index=False)
