from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t

cfg = json.loads(Path("frozen.json").read_text())
O, I, E, L, N, A, F = cfg["arms"]["A"]


def suite(part, n):
    return (
        "Flip"
        if part == "B"
        else ("InDist" if n <= 4 else "Topo" if n in (5, 7) else "Scale")
    )


def interval(v):
    assert len(v) == 5
    mean = np.mean(v)
    se = np.std(v, ddof=1) / np.sqrt(5)
    return (
        mean,
        mean - t.ppf(0.975, 4) * se,
        mean + t.ppf(0.975, 4) * se,
        2 * t.sf(abs(mean) / se, 4) if se else float(mean == 0),
    )


def tables():
    detail = []
    curves = []
    roots = []
    for seed, part, n, w in cfg["cases"]:
        with np.load(f"raw/{seed}_{part}_{n}.npz") as z:
            data = z["data"].astype(float)
            phase = z["plans"][..., 2]
            graph = z["graphs"]
            acc = z["accuracy"].astype(float)
        start = 300 if part == "A" else 420
        v = data[..., 0]
        scores = v[start:].mean(0)
        net = v.sum(0) / 50
        for j, arm in enumerate(cfg["arms"][part]):
            key = dict(part=part, suite=suite(part, n), n=n, seed=seed, arm=arm)
            pair, sign, u, d, root = acc[j].mean(0)
            detail.append(
                dict(
                    **key,
                    speed=scores[j].mean(),
                    net=net[j].mean(),
                    positive=(net[j] > 0).mean(),
                    red=data[:, j, :, 1].mean(),
                    pair=pair,
                    sign=sign,
                    undirected=u,
                    directed=d,
                    root=root,
                    pre=v[150:300, j].mean(),
                    early=v[300:420, j].mean(),
                )
            )
            curves.append(
                pd.DataFrame(
                    dict(
                        **key,
                        tick=np.arange(600),
                        seconds=(np.arange(600) + 1) / 50,
                        speed=v[:, j].mean(1),
                        net=v[:, j].mean(1).cumsum() / 50,
                        phase_positive=np.repeat((phase[:, j] > 0).mean(1), 50),
                        phase_zero=np.repeat((phase[:, j] == 0).mean(1), 50),
                    )
                )
            )
        if part == "A" and n not in (5, 7):
            same = (graph[2] == graph[0]).all((1, 2))
            reverse = (graph[2] == graph[0].transpose(0, 2, 1)).all((1, 2))
            for b in range(24):
                roots.append(
                    dict(
                        n=n,
                        seed=seed,
                        body=b,
                        orientation="same"
                        if same[b]
                        else "reverse"
                        if reverse[b]
                        else "other",
                        oracle=scores[0, b],
                        end=scores[2, b],
                        gap=scores[2, b] - scores[0, b],
                        phase_positive=float(phase[-1, 2, b] > 0),
                    )
                )
    detail = pd.DataFrame(detail)
    keys = ["part", "suite", "arm"]
    per = detail.drop(columns="n").groupby(keys + ["seed"], as_index=False).mean()

    def agg(df, k):
        rows = []
        for labels, x in df.groupby(k):
            r = dict(zip(k, labels))
            for col in detail.columns[5:]:
                r[col] = x[col].mean()
                if col in ["speed", "net"]:
                    _, r[col + "_lo"], r[col + "_hi"], _ = interval(x[col])
            rows.append(r)
        return pd.DataFrame(rows)

    rows = []
    for s in ["InDist", "Scale", "Flip"]:
        x = per[per.suite == s].pivot(index="seed", columns="arm", values="speed")
        for arm in [I, E] if s == "Flip" else [O, I, E]:
            for ref in (
                ["Frozen-" + arm] if s == "Flip" else ["zero", F, N if arm == E else A]
            ):
                mean, lo, hi, p = interval(x[arm] - x.get(ref, 0))
                rows.append(
                    dict(
                        criterion=3 if s == "Flip" else 2 if arm == E else 1,
                        suite=s,
                        arm=arm,
                        ref=ref,
                        diff=mean,
                        lo=lo,
                        hi=hi,
                        p=p,
                    )
                )
    c = pd.DataFrame(rows).sort_values("p")
    assert len(c) == 20
    c["holm"] = (c.p * np.arange(20, 0, -1)).cummax().clip(upper=1)
    c["passed"] = (c.holm < 0.05) & (c["diff"] > 0)
    return dict(
        detail=detail,
        per_seed=per,
        summary=agg(per, keys),
        by_size=agg(detail, keys + ["n"]),
        contrasts=c.sort_index(),
        curves=pd.concat(curves, ignore_index=True),
        roots=pd.DataFrame(roots),
    )


if __name__ == "__main__":
    for name, x in tables().items():
        x.to_csv("results/" + name + ".csv", index=False)
