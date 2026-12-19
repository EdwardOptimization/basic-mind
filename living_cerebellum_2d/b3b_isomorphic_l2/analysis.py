from pathlib import Path
import numpy as np
import pandas as pd
import json
from scipy.stats import t as student, ttest_1samp

cfg = json.load(open("frozen.json"))
arms = cfg["arms"]
suites = cfg["suites"]
out = Path("results")
metrics = [
    "vx",
    "red",
    "hit_red",
    "alpha",
    "gate",
    "alarm",
    "update",
    "current",
    "healthy_gate",
    "hit_alarm",
    "healthy_alarm",
    "v_error",
    "r_error",
    "near_zero",
    "negative",
    "x",
]


def frames():
    records = []
    for seed in range(31, 36):
        for suite, ns in suites.items():
            for n in ns:
                with np.load(f"raw/{seed}_{suite}_{n}.npz") as z:
                    d = z["data"].astype(float)
                avg = d.mean(2)
                x = avg[:, :, 0].cumsum(0)
                avg[:, :, 0] *= 50
                for j, arm in enumerate(
                    arms if d.shape[1] == 7 else arms[:4] + arms[5:]
                ):
                    a = d[:, j, :, 3]
                    v = pd.DataFrame(
                        np.c_[
                            avg[:, j], (abs(a) < 0.1).mean(1), (a < 0).mean(1), x[:, j]
                        ],
                        columns=metrics,
                    )
                    records.append(
                        v.assign(
                            seed=seed, suite=suite, n=n, arm=arm, tick=np.arange(600)
                        )
                    )
    by_size = pd.concat(records, ignore_index=True)
    curves = by_size.groupby(["suite", "arm", "tick"])[metrics].mean().reset_index()
    w = by_size.tick >= np.where(by_size.suite.isin(list(suites)[3:]), 420, 300)
    size = (
        by_size[w].groupby(["suite", "arm", "n", "seed"])[metrics].mean().reset_index()
    )
    seeds = size.groupby(["suite", "arm", "seed"])[metrics].mean().reset_index()
    summary = seeds.groupby(["suite", "arm"])[metrics].mean().reset_index()
    stats = []
    for k, s in enumerate(suites):
        table = seeds[seeds.suite == s].set_index(["arm", "seed"]).sort_index()

        def add(metric, ref, factor=1.0):
            delta = table.loc[arms[3], metric].to_numpy() - (
                0 if ref == "zero" else factor * table.loc[ref, metric].to_numpy()
            )
            if metric != "vx":
                delta = -delta
            test = ttest_1samp(delta, 0)
            low, high = test.confidence_interval()
            stats.append([s, metric, ref, factor, delta.mean(), low, high, test.pvalue])

        if k < 3:
            for ref in ["zero", arms[1], arms[6], arms[5]]:
                add("vx", ref)
            add("red", arms[5], 0.6)
        else:
            for ref in [arms[4], arms[0 if k == 3 else 2]]:
                add("vx", ref)
                add("red" if k == 3 else "hit_red", ref)
    c = pd.DataFrame(
        stats,
        columns=["suite", "metric", "reference", "factor", "delta", "low", "high", "p"],
    )
    order = c.p.argsort().values
    c.loc[order, "holm"] = np.maximum.accumulate(
        c.p.values[order] * np.arange(len(c), 0, -1)
    ).clip(max=1)
    c["passed"] = (c.holm < 0.05) & (c.delta > 0)
    return dict(
        summary=summary, per_seed=seeds, contrasts=c, curves=curves, by_size=size
    )


if __name__ == "__main__":
    for name, df in frames().items():
        assert np.isfinite(df.select_dtypes("number")).all().all()
        df.to_csv(out / (name + ".csv"), index=False)
