from run_g3a import *
from scipy import stats
import pandas as pd, itertools


def holm(p):
    order = np.argsort(p)
    out = np.zeros(len(p))
    out[order] = np.minimum(
        1, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    )
    return out


def rank_p(d):
    d = d[d != 0]
    r = stats.rankdata(abs(d))
    signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return np.mean(abs(signs @ r) >= abs(np.sign(d) @ r))


def extract(s, b, k):
    with np.load(f"raw/{s}_{b}_{k}.npz") as z:
        tr = z["tr"]
        e = np.linalg.norm(
            (tr[:, :3] - z["g"]) / ([0.18, 0.18, 0.065] if b else 1), axis=1
        )
        return e, tr, int(z["rss"])


def main():
    locked()
    rows = []
    for s, b, k, _ in jobs:
        e, tr, rss = extract(s, b, k)
        d = dict(
            seed=s,
            body=B[b],
            arm=A[k],
            noise=e[9000:11000].mean() - e[7000:9000].mean(),
            return20=e[15000:16000].mean(),
            last20=e[-1000:].mean(),
            p99_ms=np.percentile(tr[:, 5], 99) / 1e6,
            max_mm=1000 * tr[:, 4].max(),
            worker_peak_kib=rss,
        )
        for j, (l, h) in enumerate(
            zip([0, 9000, 11000, 15000], [9000, 11000, 15000, 18000]), 1
        ):
            d[f"S{j}"] = e[l:h].mean()
            d[f"U{j}" if b else f"hit{j}"] = (
                np.mean(tr[l:h, 3] > 0.5) if b else np.mean(e[l:h] < 0.08)
            )
        bad = ~np.isfinite(tr)
        d["nonfinite"] = bad.sum()
        d["valid_ticks"] = np.where(bad.any(1))[0][0] if bad.any() else len(tr)
        for j, h in enumerate([9000, 11000, 15000, 18000], 1):
            d[f"valid_S{j}"] = int(d["valid_ticks"] >= h)
        rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv("results/per_seed.csv", index=False)
    df.drop(columns="seed").groupby(["body", "arm"]).mean().to_csv(
        "results/summary.csv"
    )
    json.dump(
        dict(
            cpu_workers=6,
            cuda_reserved_bytes=0,
            worst_run_p99_ms=df.p99_ms.max(),
            peak_worker_kib=int(df.worker_peak_kib.max()),
            by_arm=df.groupby("arm").p99_ms.agg(["mean", "max"]).to_dict("index"),
        ),
        open("results/latency_memory.json", "w"),
        indent=2,
    )
    rows = []
    for c, b, m, a, r in json.load(open("frozen.json"))["tests"]:
        table = df[df.body == b].pivot(index="seed", columns="arm", values=m)
        d = (table[r] - table[a]).values
        lo, hi = stats.t.interval(0.95, 9, loc=d.mean(), scale=stats.sem(d))
        rows.append(
            dict(
                criterion=c,
                body=b,
                metric=m,
                subject=a,
                reference=r,
                effect=d.mean(),
                lo=lo,
                hi=hi,
                p_t=stats.ttest_rel(table[r], table[a]).pvalue,
                p_w=rank_p(d),
            )
        )
    out = pd.DataFrame(rows)
    out["holm_t"] = holm(out.p_t)
    out["holm_w"] = holm(out.p_w)
    out["holm"] = holm(np.maximum(out.p_t, out.p_w))
    out["valid"] = ~((out.reference == A[1]) & (out.body == B[1]))
    out["win"] = out.valid & (out.effect > 0) & (out.holm <= 0.05)
    out.to_csv("results/contrasts.csv", index=False)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
