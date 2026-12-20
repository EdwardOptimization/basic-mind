from run_l1d import *
import pandas as pd
from scipy import stats
import itertools

windows = dict(
    healthy=(0, 1500),
    noise=(1500, 3000),
    injury=(3000, 15000),
    early=(3000, 4000),
    late=(12000, 15000),
    immediate=(15000, 15250),
    recovery=(15000, 16500),
)


def measure():
    rows = []
    for k, arm in enumerate(arms):
        for s in range(101, 111):
            z = dict(np.load(f"raw/{k}_{s}.npz"))
            r = z["r"]
            p = z["probe"]
            row = dict(arm=arm, seed=s)
            for key, (i, j) in windows.items():
                a = r[i:j]
                row.update(
                    {
                        key: a[:, 0].mean(),
                        key + "_cap": a[:, 1].sum(),
                        key + "_up": a[:, 2].mean(),
                        key + "_updates": a[:, 5].mean(),
                    }
                )
            active = np.flatnonzero(r[15000:, 4])
            row.update(
                climb=row["late"] - row["early"],
                pre=p[0, :, 0].mean(),
                post=p[1, :, 0].mean(),
                exact=int(p[0].tobytes() == p[1].tobytes()),
                false=int(r[1500:3000, 4].any()),
                snap_ms=20 * (1 + active[-1]) if len(active) else 0,
                p99_ms=np.percentile(r[:, 6], 99) / 1e6,
                max_mm=r[:, 3].max(),
                buffer=int(z["buffer"]),
                backward=z["counts"][0],
                grad=z["counts"][1],
                ag_backward=z["counts"][2],
            )
            rows.append(row)
    return pd.DataFrame(rows)


def contrasts(df):
    pairs = (
        [
            ("C1", k, m, b)
            for k in (0, 2)
            for m, b in [("late", 4), ("late_cap", 4), ("climb", None)]
        ]
        + [("C2", k, m, 3) for k in (0, 2) for m in ("immediate", "post")]
        + [("C3", 0, m, b) for b in (1, 2) for m in ("late", "late_cap")]
    )
    rows = []
    for group, k, m, b in pairs:
        x = df[m].values.reshape(5, 10)
        d = x[k] - (0 if b == None else x[b])
        sem = stats.sem(d)
        ci = stats.t.ppf(0.975, 9) * sem
        a = d[d != 0]
        rank = stats.rankdata(abs(a))
        null = np.array(list(itertools.product([-1, 1], repeat=len(a)))) @ rank
        rows.append(
            dict(
                group=group,
                A=arms[k],
                B=arms[b] if b != None else "zero",
                metric=m,
                effect=d.mean(),
                lo=d.mean() - ci,
                hi=d.mean() + ci,
                t_p=stats.ttest_1samp(d, 0).pvalue if sem else float(not d.any()),
                w_p=np.mean(abs(null) >= abs(rank @ np.sign(a))),
            )
        )
    c = pd.DataFrame(rows)
    p = c[["t_p", "w_p"]].values.flatten()
    ix = p.argsort()
    adj = np.empty_like(p)
    adj[ix] = np.minimum(1, np.maximum.accumulate(p[ix] * np.arange(28, 0, -1)))
    c[["t_holm", "w_holm"]] = adj.reshape(-1, 2)
    c["both"] = adj.reshape(-1, 2).max(1) <= 0.05
    return c


def tables():
    d = measure()
    return {
        "per_seed": d,
        "summary": d.drop(columns="seed")
        .groupby("arm", sort=False)
        .mean()
        .reset_index(),
        "contrasts": contrasts(d),
        "matched_probe": d[["arm", "seed", "pre", "post", "exact", "snap_ms", "false"]],
    }


if __name__ == "__main__":
    t = tables()
    for key, v in t.items():
        v.to_csv("results/" + key + ".csv", index=False)
    print(
        t["summary"][
            [
                "arm",
                *windows,
                "climb",
                "late_cap",
                "pre",
                "post",
                "snap_ms",
                "false",
                "exact",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(t["contrasts"].round(4).to_string(index=False))
    print(
        t["per_seed"]
        .groupby("arm")[["p99_ms", "max_mm", "snap_ms", "healthy_updates"]]
        .max()
    )
