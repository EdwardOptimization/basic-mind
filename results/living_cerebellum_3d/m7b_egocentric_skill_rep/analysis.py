from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

arms = {
    "A": [
        "SkillRep-Full",
        "OpenLoop-GoOnly",
        "Random-Skills-L1",
        "PD-SameDiscovery",
        "Zero-Action-Stand",
    ],
    "B": ["SkillRep-Full", "Frozen-L1-SameRep", "Static-L1-SameRep", "PD-SameRep"],
}
keys = ["part", "machine", "arm"]


def extract(file):
    seed, m, p = file.stem.split("_")
    d = dict(np.load(file))
    rows = []
    if p == "E":
        for i, metric in enumerate(d["metrics"]):
            rows.append(
                dict(
                    seed=int(seed),
                    machine=m,
                    controller=["L1", "PD"][i // 12],
                    body=i % 12,
                    go_mm=metric[0, 0] * 1000,
                    phi_deg=np.rad2deg(d["bank"][i, 24]),
                    go_yaw=np.rad2deg(metric[0, 1]),
                    left_deg=np.rad2deg(metric[1, 1]),
                    right_deg=np.rad2deg(metric[2, 1]),
                )
            )
        return rows
    start = 450 if p == "B" else 0
    for i, arm in enumerate(arms[p]):
        sl = np.s_[start:, i * 12 : (i + 1) * 12]
        state = d["s"][sl]
        s = state[:, :, 1:]
        danger = (
            np.maximum.reduce(
                [abs(s[..., 0]) / 1.04, s[..., 11] / 0.65, abs(s[..., 12]) / 0.94]
            )
            > 1.1162607669830322
        )
        if p == "B":
            danger = danger[:, np.arange(12), d["fault"]]
        rows.append(
            dict(
                seed=int(seed),
                part=p,
                machine=m,
                arm=arm,
                speed=50000 * d["progress"][sl].mean(),
                captures=d["hit"][sl].sum() / 12,
                inversion=(state[:, :, 0, 4] >= 0).mean(),
                red=danger.mean(),
            )
        )
    return rows


def contrasts(per):
    out = []
    for (p, m), df in per.groupby(keys[:2]):
        for i in [1, 2, 4] if p == "A" else [1, 2]:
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
    assert len(tab) == 20
    tab["holm"] = (tab.p * np.arange(20, 0, -1)).cummax().clip(upper=1)
    tab["passed"] = (tab.holm < 0.05) & (
        tab.delta * np.where(tab.metric == "red", -1, 1) > 0
    )
    return tab


def analyze():
    files = sorted(Path("raw").glob("*.npz"))
    assert len(files) == 50
    per, skills = [], []
    for f in files:
        (skills if f.stem.endswith("_E") else per).extend(extract(f))
    per = pd.DataFrame(per)
    summary = per.drop(columns="seed").groupby(keys).mean().reset_index()
    for key, df in [
        ("per_seed", per),
        ("summary", summary),
        ("skills", pd.DataFrame(skills)),
        ("contrasts", contrasts(per)),
    ]:
        df.to_csv(f"results/{key}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    analyze()
