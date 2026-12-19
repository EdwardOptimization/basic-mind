from pathlib import Path
import json, numpy as np, pandas as pd
from scipy.stats import t, ttest_1samp

F = json.load(open("frozen.json"))
arms, labels = F["arms"], F["labels"]
seeds = range(31, 36)


def unpack(d, label):
    n = int(label[-1])
    dx = d["dx"].astype(float)
    r = d["red"].astype(float)
    hit = d["hit"].astype(float)
    a = d["snap"][:, :, : 24 * n].reshape(20, -1, 24, n).repeat(50, 0).astype(float)
    phase = d["phase"].astype(float)
    sub = [3, 4, 5, 6] if label == "Spider9" else [2, 3, 4, 5]
    for k in range(dx.shape[1]):
        j = [0, 1, None, 2, 3][k]
        if j is None:
            amp = np.full(1000, np.nan)
            spread = amp.copy()
        else:
            amp = (a[:, j] * hit).sum(2).mean(1)
            spread = (
                1 - np.abs(np.exp(1j * phase[:, j][:, :, sub]).mean(2)).mean(1)
                if label in labels[3:5]
                else np.full(1000, np.nan)
            )
        yield pd.DataFrame(
            dict(
                label=label,
                arm=arms[k],
                tick=np.arange(1000),
                v=dx[:, k].mean(1) * 50000,
                x=dx[:, k].mean(1).cumsum() * 1000,
                red=r[:, k].mean((1, 2)),
                phase_spread=spread,
                a_hit=amp if k != 2 and dx.shape[1] == 5 else np.nan,
                r_hit=(r[:, k] * hit).sum(2).mean(1) if dx.shape[1] == 5 else np.nan,
            )
        )


def ci(x):
    x = np.asarray(x)
    m = x.mean()
    w = t.ppf(0.975, 4) * x.std(ddof=1) / np.sqrt(5)
    return dict(mean=m, lo=m - w, hi=m + w)


def compute():
    rows = []
    curves = []
    for label in labels:
        samples = []
        for seed in seeds:
            with np.load(f"raw/{seed}_{label}.npz") as d:
                for frame in unpack(d, label):
                    tail = frame.iloc[750 if label.startswith("Joint") else 700 :]
                    vals = tail.mean(numeric_only=True).drop("tick").to_dict()
                    rows.append(
                        dict(
                            label=label,
                            arm=frame.arm[0],
                            seed=seed,
                            **vals,
                            pre_a=frame.a_hit[400:500].mean(),
                            pre_r=frame.r_hit[400:500].mean(),
                        )
                    )
                    samples.append(frame)
        curves.append(
            pd.concat(samples).groupby(["label", "arm", "tick"], as_index=False).mean()
        )
    raw = pd.DataFrame(rows)
    by = (
        raw.groupby(["label", "arm"], as_index=False)
        .mean(numeric_only=True)
        .drop(columns="seed")
    )
    groups = {"Trees": labels[3:5], "Chains": labels[:2], "Injury": labels[-2:]}
    per = pd.concat(
        [raw]
        + [
            raw[raw.label.isin(v)]
            .groupby(["arm", "seed"], as_index=False)
            .mean(numeric_only=True)
            .assign(label=k)
            for k, v in groups.items()
        ],
        ignore_index=True,
    )
    summary = pd.DataFrame(
        [dict(label=l, arm=a, **ci(g.v)) for (l, a), g in per.groupby(["label", "arm"])]
    )
    tests = []
    for crit, sizes, ids in [
        (1, [*labels[3:5], "Trees"], [-1, 3, 2, 1]),
        (2, labels[:2], [-1, 3]),
        (3, labels[-2:], [4, 2]),
    ]:
        for label in sizes:
            tab = per[per.label == label].pivot(index="seed", columns="arm", values="v")
            for k in ids:
                diff = tab[arms[0]] - (0 if k < 0 else tab[arms[k]])
                tests.append(
                    dict(
                        criterion=crit,
                        label=label,
                        ref="Zero" if k < 0 else arms[k],
                        **ci(diff),
                        p=ttest_1samp(diff, 0).pvalue,
                    )
                )
    c = pd.DataFrame(tests).sort_values("p")
    c["holm"] = (c.p * np.arange(len(c), 0, -1)).cummax().clip(upper=1)
    c["ok"] = (c.holm < 0.05) & (c["mean"] > 0)
    return dict(
        summary=summary,
        by_size=by,
        per_seed=per,
        contrasts=c.sort_index(),
        curves=pd.concat(curves),
    )


if __name__ == "__main__":
    for name, df in compute().items():
        df.to_csv(f"results/{name}.csv", index=False)
