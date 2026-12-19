import pandas as pd
from scipy.stats import t as student
from run_b5 import *


def tables():
    rows = []
    curves = []
    formal = Path("frozen.json").exists()
    if formal:
        validate()
    for seed, part, n, world in (
        cases() if formal else [(s, "dev", n, 0) for s in [1, 2] for n in [3, 4]]
    ):
        suite = (
            "Flip"
            if part == "B"
            else "InDist"
            if n < 5
            else "Topo"
            if n in (5, 7)
            else "Scale"
        )
        f = np.load(f"raw/{seed}_{part}_{n}.npz" if formal else f"dev/{seed}_{n}.npz")
        labels = (
            arms[part]
            if formal
            else [f"g{i // 2}-{[O, E][i % 2]}" for i in range(len(f["graphs"]))]
        )
        for j, l in enumerate(labels):
            key = dict(seed=seed, suite=suite, n=n, arm=l)
            v, r = f["data"][:, j].astype(float).transpose(2, 0, 1)
            start = 420 if part == "B" else 300
            speed = v[start:].mean(0)
            h = f["plans"][:, j, :, 2]
            rows.append(
                dict(
                    **key,
                    speed=speed.mean(),
                    lower=speed.mean()
                    - student.ppf(0.975, 23) * speed.std(ddof=1) / np.sqrt(24),
                    net=v.mean() * 12,
                    red=r.mean(),
                    pre=v[150:300].mean(),
                    **dict(
                        zip(
                            ["pair", "sign", "undir", "directed", "root"],
                            f["accuracy"][j].mean(0),
                        )
                    ),
                )
            )
            curves.append(
                pd.DataFrame(
                    dict(
                        **key,
                        step=np.arange(600),
                        speed=v.mean(1),
                        mm=v.mean(1).cumsum() * 0.02,
                        positive=(h > 0).mean(1).repeat(50),
                        red=r.mean(1),
                    )
                )
            )
    detail = pd.DataFrame(rows)
    avg = lambda keys: detail.groupby(keys, as_index=False)[
        ["speed", "net", "red", "pre", "pair", "sign", "undir", "directed", "root"]
    ].mean()
    ps = avg(["suite", "seed", "arm"])
    out = dict(
        curves=pd.concat(curves, ignore_index=True),
        by_size=avg(["suite", "n", "arm"]),
        summary=avg(["suite", "arm"]),
        per_seed=ps,
        detail=detail,
    )
    tests = []
    if formal:

        def contrast(index, suite, l, b):
            x = ps[ps.suite == suite].pivot(index="seed", columns="arm", values="speed")
            delta = x[l] - (x[b] if b else 0)
            assert len(delta) == 5 and delta.sem() > 0
            d = delta.mean()
            w = student.ppf(0.975, 4) * delta.sem()
            tests.append(
                dict(
                    criterion=index,
                    suite=suite,
                    arm=l,
                    ref=b or "zero",
                    diff=d,
                    lo=d - w,
                    hi=d + w,
                    p=2 * student.sf(abs(d / delta.sem()), 4),
                )
            )

        for suite in ["InDist", "Scale"]:
            for l in main:
                for b in [None, F, N if l == E else A]:
                    contrast(2 if l == E else 1, suite, l, b)
        for l in [I, E]:
            contrast(3, "Flip", l, "Frozen-" + l)
        tests = pd.DataFrame(tests).sort_values("p")
        tests["holm"] = (tests.p * np.arange(20, 0, -1)).cummax().clip(upper=1)
        tests["win"] = (tests.holm < 0.05) & (tests.lo > 0)
        out["contrasts"] = tests
    else:
        out["contrasts"] = detail[["seed", "n", "arm", "lower"]].assign(
            lower_minus_gate=detail.lower - 20
        )
    return out


if __name__ == "__main__":
    for name, df in tables().items():
        df.to_csv(f"results/{name}.csv", index=False)
