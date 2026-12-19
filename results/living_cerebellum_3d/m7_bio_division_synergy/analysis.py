from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

names = ["Snake6", "Quad8", "Hex12", "Alien5"]
arms = {
    "A": ["BioDiv-Full", "Random-Synergy-L1", "PD-SameL2", "Zero-Action-Stand"],
    "B": ["BioDiv-Full", "Frozen-L1-SameSkill", "Static-L1-SameSkill", "PD-SameSkill"],
}
keys = ["part", "machine", "arm"]
metrics = ["speed", "inverted", "red", "alpha"]


def extract(f):
    seed, name, p = f.stem.split("_")
    d = dict(np.load(f))
    state = d["s"][:, :, 1:]
    alarm = (
        np.maximum.reduce(
            [
                abs(state[..., 0]) / 1.04,
                state[..., 11] / 0.65,
                abs(state[..., 12]) / 0.94,
            ]
        )
        > 1.1162607669830322
    )
    inv = d["s"][:, :, 0, 4] >= 0
    for i, a in enumerate(arms[p]):
        sl = slice(i * 12, i * 12 + 12)
        speed = d["progress"][:, sl] * 50000
        risk = alarm[:, sl]
        al = d["alpha"][:, sl]
        if p == "B":
            risk = risk[:, np.arange(12), d["j"]]
            if i != 3:
                al = al[:, np.arange(12), d["j"]]
        arrays = [speed, inv[:, sl], risk, al]

        def row(l, r):
            return [p, name, a, int(seed)] + [
                float(x[l:r].mean()) if x.size else np.nan for x in arrays
            ]

        step = 40 if p == "A" else 10
        yield (
            row(1200 if p == "A" else 400, None),
            [
                row(l, l + step) + [l / 50, min(l + step, len(speed)) / 50]
                for l in range(0, len(speed), step)
            ],
        )


def contrasts(per):
    out = []
    for (p, m), df in per.groupby(keys[:2]):
        for i in [1, 3] if p == "A" else [1, 2]:
            for metric in ["speed"] if p == "A" else ["speed", "red"]:
                tab = df.pivot(index="seed", columns="arm", values=metric)
                x = tab[arms[p][0]] - tab[arms[p][i]]
                assert len(x) == 5
                mu = x.mean()
                se = x.sem()
                t = mu / se if se else (0 if not mu else np.sign(mu) * 1e100)
                margin = stats.t.ppf(0.975, 4) * se
                out.append(
                    [
                        p,
                        m,
                        arms[p][i],
                        metric,
                        mu,
                        mu - margin,
                        mu + margin,
                        t,
                        2 * stats.t.sf(abs(t), 4),
                    ]
                )
    tab = pd.DataFrame(
        out,
        columns=[
            "part",
            "machine",
            "against",
            "metric",
            "delta",
            "low",
            "high",
            "t",
            "p",
        ],
    ).sort_values("p")
    assert len(tab) == 16
    tab["holm"] = (tab.p * np.arange(16, 0, -1)).cummax().clip(upper=1)
    tab["passed"] = (tab.holm < 0.05) & (
        tab.delta * np.where(tab.metric == "red", -1, 1) > 0
    )
    return tab


def calculate():
    rows, curves = zip(
        *(pair for f in sorted(Path("raw").glob("*.npz")) for pair in extract(f))
    )
    cols = keys + ["seed"] + metrics
    per = pd.DataFrame(rows, columns=cols)
    assert len(per) == 120
    summary = per.groupby(keys)[metrics].mean().reset_index()
    curve = (
        pd.DataFrame(sum(curves, []), columns=cols + ["start", "end"])
        .groupby(keys + ["start", "end"])[metrics]
        .mean()
        .reset_index()
    )
    return dict(
        per_seed=per, summary=summary, contrasts=contrasts(per), learning_curves=curve
    )


if __name__ == "__main__":
    for k, v in calculate().items():
        v.to_csv("results/" + k + ".csv", index=False)
