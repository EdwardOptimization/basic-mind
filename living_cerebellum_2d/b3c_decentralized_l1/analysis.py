from pathlib import Path
import numpy as np, pandas as pd, json
from scipy.stats import ttest_1samp

out = Path("results")
D, G, P, B, F, N, Z, Q, S = (
    "Decent-Full Global-Full L2+PureReflex Babble+Reflex Decent-Frozen Decent-NoZ-MPC Decent-ZeroPrior Global-ZeroPrior Decent-FixedStanding".split()
)
metrics = "vx red hit_red alpha gate alarm amp omega phase bias x pos neg".split()


def frames():
    cfg = json.load(open("frozen.json"))
    tables = []
    for path in sorted(Path("raw").glob("*.npz")):
        seed, suite, n = path.stem.split("_")
        with np.load(path) as f:
            d = f["data"].astype(float)
            avg = d.mean(2)
            for i, arm in enumerate(f["arms"]):
                a = avg[:, i]
                h = d[:, i, :, 8]
                v = pd.DataFrame(
                    np.c_[a, a[:, 0].cumsum(), (h > 0).mean(1), (h < 0).mean(1)],
                    columns=metrics,
                )
                v.vx *= 50
                tables.append(
                    v.assign(
                        seed=int(seed),
                        suite=suite,
                        n=int(n),
                        arm=str(arm),
                        tick=np.arange(600),
                    )
                )
    allrows = pd.concat(tables)

    def group(x, cols):
        return x.groupby(["suite", "arm"] + cols, as_index=False)[metrics].mean()

    curves = group(allrows, ["tick"])
    size = group(
        allrows[
            allrows.tick
            >= np.where(allrows.suite.isin(["PolarityFlip", "JointLock"]), 420, 300)
        ],
        ["n", "seed"],
    )
    seeds = group(size, ["seed"])
    summary = group(seeds, [])
    tests = []
    for suite in cfg["suites"]:

        def add(a, ref, col="vx"):
            w = seeds[seeds.suite == suite].pivot(
                index="seed", columns="arm", values=col
            )
            diff = w[a] - (
                0 if ref == "zero" else (0.6 if col == "red" else 1) * w[ref]
            )
            if col == "red":
                diff = -diff
            test = ttest_1samp(diff, 0)
            tests.append(
                [
                    suite,
                    a,
                    ref,
                    col,
                    diff.mean(),
                    *test.confidence_interval(),
                    test.pvalue,
                ]
            )

        if suite in ("Scale", "Topo"):
            for ref in ("zero", G, B):
                add(D, ref)
            add(D, P, "red")
        if suite == "PolarityFlip":
            for ref in (F, N):
                add(D, ref)
        if suite in ("InDist", "Scale"):
            for ref in ("zero", S, Q):
                add(Z, ref)
    c = pd.DataFrame(
        tests, columns="suite arm ref metric delta lo hi p".split()
    ).sort_values("p")
    c["holm"] = (c.p * np.arange(len(c), 0, -1)).cummax().clip(upper=1)
    c["passed"] = (c.holm < 0.05) & (c.delta > 0)
    return dict(
        summary=summary,
        per_seed=seeds,
        by_size=size,
        contrasts=c.sort_index().reset_index(drop=True),
        curves=curves,
    )


if __name__ == "__main__":
    for key, value in frames().items():
        value.to_csv(out / (key + ".csv"), index=False)
