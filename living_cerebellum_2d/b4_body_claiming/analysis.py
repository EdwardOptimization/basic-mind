import pandas as pd
from scipy.stats import t as student
from run_b4 import *

metrics = ["mse", "red", "speed", "alpha"]
acc = ["pair_acc", "sign_acc", "undir_F1", "dir_F1", "root_acc"]


def group(task, n):
    return (
        "Damage"
        if task == "PolarityFlip"
        else "InDist"
        if n < 5
        else "Topo"
        if n in (5, 7)
        else "Scale"
    )


def raw(seed, task, n):
    return np.load(f"raw/{seed}_{task}_{n}.npz")


def compute():
    rows = []
    curves = []
    for seed, task, n, _ in cases():
        with raw(seed, task, n) as f:
            data = f["data"].astype(float).mean(2)
            quality = dict(zip((Ca, Ki, W), f["accuracy"].astype(float).mean(1)))
            for j, l in enumerate(arms(task)):
                key = [task, group(task, n), n, seed, l]
                start = {"Crawl": 300, "PolarityFlip": 420}.get(task, 0)
                rows.append(
                    key
                    + list(data[start:, j].mean(0))
                    + list(quality.get(l, [None] * 5))
                )
                for i, x in enumerate(data[:, j]):
                    curves.append(key + [i, *x])
    cols = ["task", "suite", "n", "seed", "arm"]
    df = pd.DataFrame(rows, columns=cols + metrics + acc)
    cv = pd.DataFrame(curves, columns=cols + ["step"] + metrics)

    def avg(drop):
        return (
            df.drop(columns=drop)
            .groupby([x for x in cols if x not in drop], as_index=False)
            .mean()
        )

    per = avg(["n"])
    tests = []
    for (task, suite), part in per.groupby(["task", "suite"]):

        def test(family, l, ref, metric, direction=1):
            x = part.pivot(index="seed", columns="arm", values=metric)
            d = direction * (x[l] - (0 if ref == "zero" else x[ref]))
            assert len(d) == 5 and np.isfinite(d).all()
            m = d.mean()
            se = d.sem()
            w = student.ppf(0.975, 4) * se
            p = 2 * student.sf(abs(m) / se, 4) if se else float(m == 0)
            tests.append([family, task, suite, l, ref, metric, m, m - w, m + w, p])

        for l in (Ca, Ki):
            if task == "PostureTrack":
                for k in acc[2:4]:
                    test(1, l, W, k)
                for ref in (W, N, R):
                    test(2, l, ref, "mse", -1)
                test(2, l, R, "red", -1)
            if task == "Shuffled+Sign":
                test("S", l, Os, "mse", -1)
            if task == "Crawl" and suite == "Scale":
                for ref in ("zero", W, N):
                    test(3, l, ref, "speed")
            if task == "PolarityFlip":
                test(3, l, Fc if l == Ca else Fk, "speed")
    tests = pd.DataFrame(
        tests, columns="family task suite arm ref metric gain lo hi p".split()
    ).sort_values("p")
    tests["holm"] = (tests.p * np.arange(len(tests), 0, -1)).cummax().clip(upper=1)
    tests["win"] = (tests.lo > 0) & (tests.holm < 0.05)
    return dict(
        summary=avg(["seed", "n"]),
        per_seed=per,
        by_size=avg(["seed"]),
        contrasts=tests,
        curves=cv,
    )


if __name__ == "__main__":
    for name, x in compute().items():
        x.to_csv(f"results/{name}.csv", index=False)
