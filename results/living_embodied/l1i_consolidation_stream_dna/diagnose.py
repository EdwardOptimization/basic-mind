"""Unpooled trajectories and washout accounting for the development cohort."""

from lab import *
import pandas as pd
import json


def diagnostics():
    audit = json.loads(Path("results/audit.json").read_text())
    df = pd.read_csv("results/dev_summary.csv")
    r = np.load(f"raw/dev{audit['run']}.npz")["r"]
    timecourse = []
    for (_, life), trace in zip(df.iterrows(), r):
        for k, window in enumerate(trace.reshape(66, 250, -1)):
            row = dict(arm=life.arm, seed=life.seed, start_s=5 * k)
            row.update(zip(signals[:9], window[:, :9].mean(0, dtype="d")))
            row["captures"] = int(window[-1, 14] - (trace[k * 250 - 1, 14] if k else 0))
            row["upright_min"] = window[:, 13].min()
            timecourse.append(row)
    pd.DataFrame(timecourse).to_csv("results/dev_5s.csv", index=False)
    # Restrict to pre-probe bins. Probe shutdown is imposed externally.
    summary = []
    for name, y in df.groupby("arm", sort=False):
        rows = r[y.index, 3000:13500]
        peak = y.peak_30s_v
        pure = y.pure_v
        eligible = peak > 0
        retention = pure[eligible].sum() / peak[eligible].sum()
        summary.append(
            dict(
                arm=name,
                early=y.early_post_shock.mean(),
                late=y.late_v.mean(),
                pure=pure.mean(),
                median=pure.median(),
                ge40=sum(pure >= 40),
                low=sum(pure < 10),
                falls=int(y.fall.sum()),
                peak=peak.mean(),
                loss=(peak - pure).clip(lower=0).mean(),
                retention=retention,
                n_pos=int(eligible.sum()),
                sigma_start=rows[:, :1500, 3].mean() if name != "Frozen-Base" else 0,
                sigma_end=rows[:, -1500:, 3].mean() if name != "Frozen-Base" else 0,
            )
        )
    s = pd.DataFrame(summary)
    s.to_csv("results/dev_diagnostics.csv", index=False)
    print(s.round(4).to_string(index=False))
    print(
        df.iloc[:8][
            [
                "seed",
                "fall",
                "peak_30s_v",
                "early_post_shock",
                "late_v",
                "pure_v",
                "sigma_first",
                "sigma_last",
                "return_ms",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("30s bins")
    print(r[:8, 3000:15000, :9].reshape(8, 8, 1500, 9).mean((0, 2)).round(4))
    print("run history")
    for i in range(1, audit["run"] + 1):
        m = pd.read_csv(f"results/dev_summary{i}.csv").iloc[:8]
        print(i, m.pure_v.mean(), m.pure_v.median(), m.late_v.mean(), m.fall.sum())


if __name__ == "__main__":
    diagnostics()
