from failures import failures
from soup_3d_m2 import *
import pandas as pd
from scipy.stats import t as student

groups = {"InDist-3D": names[:1], "Scale-3D": names[1:3], "Legged-3D": names[3:]}


def group(m):
    return next(g for g, v in groups.items() if m in v)


def records():
    scores = []
    claims = []
    for s in range(31, 36):
        for m in names:
            d = np.load(f"raw/{s}_{m}.npz")
            f = lambda g: (
                2 * (d[g] * d["A"]).sum((1, 2)) / (d[g] + d["A"]).sum((1, 2))
            ).mean()
            claims.append(
                [
                    s,
                    m,
                    (d["P"] == d["p"]).mean(),
                    (d["L"] == d["sign"]).mean(),
                    f("K"),
                    f("C"),
                ]
            )
            X = d["X"]
            trace = d["trace"]
            up = d["root_up"]
            for j, l in enumerate(d["labels"]):
                x = X[:, j]
                a = trace[:, j]
                if len(l) == 2:
                    r = a[:, np.arange(12), d["hit"], 1]
                    alpha = a[:, np.arange(12), d["hit"], 2].mean(1)
                else:
                    r = a[..., 1]
                    alpha = a[..., 2].mean((1, 2))
                scores.append(
                    [
                        s,
                        m,
                        l,
                        (x[350] - x[0]).mean() / 7,
                        (x[-1] - x[350]).mean() / 7,
                        (x[-1] - x[0]).mean(),
                        (x[-1] - x[0]).mean() / 14,
                        (x[-1] - x[550]).mean() / 3,
                        r[550:].astype(float).mean(),
                        alpha[550:].astype(float).mean(),
                        (up[:, j] < 0).mean(),
                        (x[-1] <= x[0]).sum(),
                    ]
                )
                for event in failures(s, m):
                    if event["arm"] == l:
                        scores[-1][4:] = [np.nan] * 7
                        if event["invalid_from"] <= 350:
                            scores[-1][3] = np.nan
    return pd.DataFrame(
        scores,
        columns="seed morph arm early late net speed tail red alpha inverted nonpositive".split(),
    ), pd.DataFrame(claims, columns="seed morph pairing polarity K C".split())


def pairs():
    for m in list(groups)[1:] + names[1:]:
        for a in "KC":
            for b in "SZ":
                yield m, a, b, "late"
    for m in ["Snake6", "Quad8"]:
        for a in "KC":
            for b, k in [("F", "tail"), ("N", "tail"), ("F", "red")]:
                yield m, a + "I", a + b, k


def summarize(df, keys):
    return (
        df.groupby(keys)
        .agg(lambda v: v.mean(skipna=False))
        .drop(columns="seed")
        .reset_index()
    )


def run():
    df, claims = records()
    for table, key in [(df, "per_seed"), (claims, "claiming")]:
        table.to_csv("results/" + key + ".csv", index=False)
    pooled = (
        df.assign(morph=df.morph.map(group))
        .groupby(["seed", "morph", "arm"])
        .agg(lambda v: v.mean(skipna=False))
        .reset_index()
    )
    both = pd.concat([df, pooled])
    summarize(both, ["morph", "arm"]).to_csv("results/summary.csv", index=False)
    rows = []
    for m, a, b, k in pairs():
        z = both[both.morph == m].pivot(index="seed", columns="arm", values=k)
        v = z[a] - z[b]
        se = v.sem(skipna=False)
        delta = v.mean(skipna=False)
        h = student.ppf(0.975, 4) * se
        stat = delta / se if se else 0
        rows.append(
            [
                m,
                a,
                b,
                k,
                delta,
                delta - h,
                delta + h,
                stat,
                2 * student.sf(abs(stat), 4),
            ]
        )
    out = pd.DataFrame(rows, columns="morph arm control metric delta lo hi t p".split())
    ix = out.p.fillna(1).to_numpy().argsort()
    out.loc[ix, "holm"] = np.minimum(
        1, np.maximum.accumulate(out.p.fillna(1).values[ix] * np.arange(len(ix), 0, -1))
    )
    out.loc[out.p.isna(), "holm"] = np.nan
    out["pass_test"] = (out.holm < 0.05) & (
        out.delta * np.where(out.metric == "red", -1, 1) > 0
    )
    out.to_csv("results/contrasts.csv", index=False)


if __name__ == "__main__":
    run()
