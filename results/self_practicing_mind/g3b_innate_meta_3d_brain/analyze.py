from eval_g3b import *
import pandas as pd
from scipy import stats
from itertools import product


def suite(n):
    return SUITES[0 if n in (6, 8) else 1 if n == 5 else 2]


def reach(a):
    # first completed 1s window
    j = np.flatnonzero(np.convolve(a, np.ones(50) / 50, "valid") >= 0.75)
    return (j[0] + 50) / 50 if j.size else 10.02


def read():
    rows = []
    latency = {}
    curves = {}
    for seed, n, i in tasks():
        with np.load(path(seed, n, i)) as z:
            r = z["reward"]
            up = z["upright"] > 0.5
            k = (suite(n), ARMS[i])
            latency.setdefault(k, []).extend(z["ns"].tolist())
            curves.setdefault(k, []).append(r)
            rows.append(
                (
                    *k,
                    seed,
                    n,
                    r[:200].mean(),
                    r[200:500].mean(),
                    r[500:].mean(),
                    up[200:500].mean(),
                    up[500:].mean(),
                    reach(r[:500]),
                    reach(r[500:]),
                    np.abs(z["u"]).mean(),
                    z["sigma"].mean(),
                )
            )
    d = pd.DataFrame(
        rows,
        columns="suite arm seed dof early pre post upright_pre upright_post spawn_s recovery_s abs_action sigma".split(),
    )
    d.to_csv("results/per_body.csv", index=False)
    p = (
        d.drop(columns="dof")
        .groupby(["suite", "arm", "seed"], sort=False)
        .mean()
        .reset_index()
    )
    p.to_csv("results/per_seed.csv", index=False)
    a = p.drop(columns="seed").groupby(["suite", "arm"], sort=False).mean()
    a["p99_ms"] = [np.percentile(latency[k], 99) / 1e6 for k in a.index]
    a.to_csv("results/summary.csv")
    tr = pd.read_csv("results/train_curve.csv")
    json.dump(
        dict(
            device="RTX 5080 training / CPU evaluation",
            peak_reserved=int(tr.peak_reserved.max()),
            timing="single sample, tensors ready through numpy output, no physics or optimizer",
            p99_ms={"/".join(k): v for k, v in a.p99_ms.items()},
            state_bytes={n: 4 * (4 * n * n + 2 * n + 12) for n in (5, 6, 8, 10)},
            parameters=sum(a.numel() for a in Brain().parameters()),
        ),
        open("results/latency_memory.json", "w"),
        indent=2,
    )
    return p, curves


def compare(p):
    rows = []
    for phase in ["pre", "post"]:
        for s in SUITES:
            a = p[p.suite == s].pivot(index="seed", columns="arm", values=phase)
            for i in (
                [1, 4]
                if phase == "post"
                else [1, 2, 3, 4]
                if s == SUITES[0]
                else [1, 2, 4]
            ):
                d = (a[ARMS[0]] - a[ARMS[i]]).values
                m = d.mean()
                ci = stats.t.ppf(0.975, 9) * stats.sem(d)
                pt = stats.ttest_1samp(d, 0).pvalue if d.std() else float(m == 0)
                q = d[d != 0]
                ranks = stats.rankdata(abs(q))
                w = np.abs(np.array(list(product([-1, 1], repeat=len(q)))) @ ranks)
                pw = np.mean(w >= abs(np.sign(q) @ ranks))
                rows.append((phase, s, ARMS[i], m, m - ci, m + ci, pt, pw, max(pt, pw)))
    c = pd.DataFrame(
        rows,
        columns="phase suite comparator delta low high t_p wilcoxon_p joint_p".split(),
    ).sort_values("joint_p")
    c["holm"] = np.minimum(
        1, np.maximum.accumulate(c.joint_p.values * np.arange(len(c), 0, -1))
    )
    c["win"] = (c.holm < 0.05) & (c.delta > 0)
    c.to_csv("results/contrasts.csv", index=False)


if __name__ == "__main__":
    compare(read()[0])
