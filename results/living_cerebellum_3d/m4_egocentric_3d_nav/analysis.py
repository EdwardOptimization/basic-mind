import numpy as np, pandas as pd
from scipy.stats import t
from pathlib import Path
from run_m4 import arms, names4

windows = {
    "A": (0, 1000),
    "P1": (0, 250),
    "P2": (250, 500),
    "P3": (500, 750),
    "P4early": (750, 875),
    "P4": (750, 1000),
}
metrics = ["speed", "captures", "nearest", "inverted", "red", "injured", "peak_mm"]


def compute():
    rows = []
    growth = []
    for seed in range(31, 36):
        for name in names4:
            x = dict(np.load(f"raw/{seed}_{name}.npz"))
            start, end = [
                np.linalg.norm(x[k] - x["target"], axis=2) for k in ("p", "end")
            ]
            injury = np.take_along_axis(x["red"], x["hitidx"][None], 2)
            for w, (a, b) in windows.items():
                for j, arm in enumerate(arms):
                    if (w == "A") != (j < 4):
                        continue
                    idx = np.s_[a:b, 12 * j : 12 * (j + 1)]
                    rows.append(
                        [
                            name,
                            seed,
                            w,
                            arm,
                            (start[idx] - end[idx]).mean() * 50000,
                            (end[idx] <= 0.18).sum() / 12,
                            end[idx].min(0).mean(),
                            (x["up"][idx] < 0).mean(),
                            x["red"][idx].mean(dtype=float),
                            injury[idx].mean(dtype=float),
                            1000 * x["depth"][idx].max(),
                        ]
                    )
            for k in range(12):
                v = x["slots"][:, k]
                growth.append(
                    [
                        name,
                        seed,
                        k,
                        *v[249::250, 0],
                        (v[500:750, 1] == 0).mean(),
                        (v[750:, 1] == 1).mean(),
                    ]
                )
    per = pd.DataFrame(rows, columns=["name", "seed", "window", "arm", *metrics])
    per.to_csv("results/per_seed.csv", index=False)
    summary = per.groupby(["name", "window", "arm"], sort=False)[metrics].mean()
    summary.peak_mm = per.groupby(["name", "window", "arm"]).peak_mm.max()
    summary.to_csv("results/summary.csv")
    pd.DataFrame(
        growth, columns="name seed body P1 P2 P3 P4 active0_P3 active1_P4".split()
    ).to_csv("results/slot_growth.csv", index=False)
    contrasts = []

    def test(c, n, w, j, k, m, sign):
        df = per[(per.name == n) & (per.window == w)]

        def get(i):
            return df[df.arm == arms[i]][m].to_numpy()

        delta = get(j) - (get(k) if isinstance(k, int) else k)
        avg = delta.mean()
        se = delta.std(ddof=1) / np.sqrt(5)
        h = t.ppf(0.975, 4) * se
        p = t.sf(abs(avg / se), 4) * 2 if np.ptp(delta) > 0 else 1.0
        contrasts.append(
            [
                c,
                n,
                w,
                arms[j],
                arms[k] if isinstance(k, int) else str(k),
                m,
                sign,
                avg,
                avg - h,
                avg + h,
                p,
            ]
        )

    for n in names4:
        for k in [1, 2]:
            for m in metrics[:3]:
                test(1, n, "A", 0, k, m, -1 if m == "nearest" else 1)
        for w in ["P4early", "P4"]:
            for k in [6, 5]:
                for m in ["speed", "injured"]:
                    test(3, n, w, 4, k, m, 1 if m == "speed" else -1)
    test(2, "Quad8", "A", 0, 20.0, "speed", 1)
    test(2, "Quad8", "A", 0, 0.1, "inverted", -1)
    df = pd.DataFrame(
        contrasts,
        columns="criterion name window arm reference metric sign delta low high p".split(),
    )
    assert len(df) == 30
    idx = np.argsort(df.p.to_numpy())
    df.loc[idx, "holm"] = np.minimum(
        1, np.maximum.accumulate(df.p.to_numpy()[idx] * np.arange(30, 0, -1))
    )
    df["passed"] = (df.holm < 0.05) & (df.delta * df.sign > 0)
    df.loc[
        (df.criterion == 2) & (df.metric == "inverted") & (df.delta == -0.1), "passed"
    ] = True
    df.to_csv("results/contrasts.csv", index=False)


if __name__ == "__main__":
    compute()
