from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as student
from soup_3d_m8 import Body
from run_m8 import wiring, alarm, names

arms = {
    "A": [
        "FullStack-Blind",
        "OpenLoop-GoOnly",
        "Random-Skills-Blind",
        "Zero-Action-Stand",
    ],
    "B": [
        "FullStack-Slots",
        "FullStack-WorkingOnly",
        "FullStack-FrozenSlots",
        "FullStack-StaticL1",
    ],
}


def files():
    for seed in range(31, 36):
        for name in names:
            yield (
                seed,
                name,
                [dict(np.load(f"raw/{seed}_{name}_{s}.npz")) for s in "CEAB"],
            )


def measures():
    rows = []
    claims = []
    skills = []
    growth = []
    for seed, name, (c, e, a, z) in files():
        b, n = c["p"].shape
        P, S = wiring(seed, 9, n, b)
        for k in range(b):
            conn = Body(name, seed, 9, k).A
            truth = conn + conn.T
            g = c["G"][k]
            key = dict(name=name, seed=seed, body=k)
            claims.append(
                dict(
                    **key,
                    pair=(P[k] == c["p"][k]).mean(),
                    sign=(S[k] == c["h"][k]).mean(),
                    f1=2 * (truth * g).sum() / (truth + g).sum(),
                )
            )
            m = e["metrics"][k]
            skills.append(
                dict(
                    **key,
                    go=m[0, 0] * 1250,
                    left=m[1, 1] / 0.8,
                    right=m[2, 1] / 0.8,
                    phi=e["bank"][k, 24],
                    bytes=e["bank"][k].nbytes,
                )
            )
            for j in range(4):
                i = 400 * j
                K = z["K"][:, k]
                idx = np.flatnonzero(z["active"][i : i + 400, k] == j % 2)
                success = bool(
                    len(idx) and idx[0] < 10 and (j % 2 == 0 or K[i - 1] > 0)
                )
                growth.append(
                    dict(
                        **key,
                        phase=j + 1,
                        K=K[i + 399],
                        extra=int(K[i + 399] > (K[i - 1] if i else 0)),
                        hit10=int(success),
                        hit4=int(success and idx[0] < 4),
                        latency=int(idx[0] + 1) if len(idx) else 401,
                    )
                )
        for tag, v in [("A", a), ("B", z)]:
            alerts = alarm(v["s"][:, :, 1:])
            red = (
                alerts.mean(2)
                if tag == "A"
                else alerts[:, np.arange(4 * b), np.tile(z["fault"], 4)]
            )
            for j, arm in enumerate(arms[tag]):
                for phase, i, d in (
                    [("S3", 0, 1000)]
                    if tag == "A"
                    else [
                        (f"P{p + 1}" + ("a" if w == 125 else ""), 400 * p, w)
                        for p in range(4)
                        for w in (125, 400)
                    ]
                ):
                    ix = np.s_[i : i + d, j * b : (j + 1) * b]
                    rows.append(
                        dict(
                            name=name,
                            seed=seed,
                            phase=phase,
                            arm=arm,
                            speed=v["progress"][ix].mean() * 50000,
                            red=red[ix].mean(),
                            inv=(v["s"][ix][:, :, 0, 4] >= 0).mean(),
                            hits=v["hit"][ix].sum() / b,
                        )
                    )
    return [pd.DataFrame(x) for x in (claims, skills, growth, rows)]


def contrasts(df):
    rows = []
    for name in names:
        for phase, metric in [
            ("S3", "speed"),
            ("P4a", "red"),
            ("P4", "red"),
            ("P4a", "speed"),
            ("P4", "speed"),
        ]:
            order = arms["A" if phase == "S3" else "B"]
            table = df[(df.name == name) & (df.phase == phase)].pivot(
                index="seed", columns="arm", values=metric
            )
            for other in order[1:]:
                d = table[order[0]] - table[other]
                m = d.mean()
                se = d.std() / np.sqrt(5)
                ci = student.ppf(0.975, 4) * se
                p = 2 * student.sf(abs(m / se), 4) if se else float(m == 0)
                rows.append(
                    dict(
                        name=name,
                        phase=phase,
                        metric=metric,
                        control=other,
                        diff=m,
                        lo=m - ci,
                        hi=m + ci,
                        p=p,
                    )
                )
    out = pd.DataFrame(rows).sort_values("p", kind="stable")
    out["holm"] = np.minimum(
        1, np.maximum.accumulate(out.p * np.arange(len(out), 0, -1))
    )
    out["win"] = (out.holm < 0.05) & np.where(
        out.metric == "red", out["diff"] < 0, out["diff"] > 0
    )
    return out.sort_index()


def generate():
    claims, skills, growth, df = measures()
    for f, x in zip(
        "claiming skills slot_growth per_seed summary contrasts".split(),
        [
            claims,
            skills,
            growth,
            df,
            df.groupby(["name", "phase", "arm"], sort=False, as_index=False)[
                ["speed", "red", "inv", "hits"]
            ].mean(),
            contrasts(df),
        ],
    ):
        x.to_csv("results/" + f + ".csv", index=False)


if __name__ == "__main__":
    generate()
