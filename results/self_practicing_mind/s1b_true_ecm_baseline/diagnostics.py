"""Descriptive checks, separate from the frozen hypothesis family."""

import numpy as np
import pandas as pd

d = pd.read_csv("results/per_seed.csv")
print(
    d.groupby(["body", "arm"])
    .mean()[
        [
            "s1",
            "noise",
            "s3",
            "r2",
            "r5",
            "pre",
            "post",
            "forget",
            "early",
            "late",
            "sleep",
            "a1",
            "a2",
            "a3",
            "c1",
            "c2",
        ]
    ]
    .round(5)
    .to_string()
)
for b, (_, group) in enumerate(d[d.arm == "S1b-TrueECM"].groupby("body")):
    rows = []
    for r in group.itertuples():
        with np.load(f"raw/{b}_0_{r.seed}.npz") as z:
            k = z["winner"]
            h = z["stiff"][:, 0]
            row = dict(
                seed=r.seed,
                healthy=r.a1 == 1,
                false_noise=r.false_noise > 0,
                gain=r.gain > 0,
                clean=r.a2 == 1 and r.a3 == 2 and r.injured_new > 0.5,
                moved=k[7499] != 0,
                fast=k[7499] != 0 and r.first0_ms < 200,
                first=r.first0_ms,
                c_gain=r.c2 >= r.c1,
                no_loss=r.post <= r.pre,
                sleep=r.sleep > 0,
                time0=r.return0,
                noise_sleep=z["sleep"][4500:5250].mean(),
                delta=h[5249] - h[4499],
            )
            rows.append(row)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(df.sum())
print(pd.read_csv("results/contrasts.csv").round(6).to_string(index=False))
