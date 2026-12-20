from run_u1 import jobs, arms, names, np, json, Path
import pandas as pd
from scipy import stats

out = Path("results")


def scores():
    rows = []
    physics = {}
    timings = {}
    for kind, s, _ in jobs:
        key = kind + str(s)
        meta = json.load(open("raw/" + key + ".json"))
        d = np.load("raw/" + key + ".npz")
        n = meta["n"]
        monitors = np.array(
            [meta["off"], meta["setup"]] + [x[:4] for x in meta["health"].values()]
        )
        physics[key] = dict(
            initial=meta["initial"],
            peak_mm=monitors[:, 0].max() * 1000,
            self=int(monitors[:, 1].sum()),
            limb=int(monitors[:, 2].sum()),
            steps=int(monitors[:, 3].sum()),
            reject=len(meta["rejected"]),
        )
        timings[key] = meta["ms"]
        for i, k in enumerate(arms):
            x = d[k][300 if i >= 7 else 0 :]
            success = np.flatnonzero(
                np.convolve((x[:, 5] > 0.5).astype(int), np.ones(50), "valid") == 50
            )
            j = meta["health"][k][4]
            rows.append(
                dict(
                    kind=kind,
                    seed=s,
                    legs="-".join(map(str, meta["legs"])),
                    N=n,
                    pair=meta["paired"],
                    correct=meta["correct"],
                    arm=k,
                    speed=50000 * x[:, 11].mean(),
                    hits=x[:, 12].sum(),
                    one=float(x[:, 12].sum() > 0),
                    two=float(x[:, 12].sum() > 1),
                    down=(x[:, 5] < 0.15).mean(),
                    success=float(bool(success.size)),
                    time=(success[0] + 50) / 50 if success.size else np.nan,
                    red=(abs(x[:, 13 + j]) > 1.04).mean() if j >= 0 else np.nan,
                    retries=meta["health"][k][5],
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(out / "machines.csv", index=False)
    rand = df[df.kind == "Rand"]
    table = (
        rand[rand.arm == "full"]
        .set_index("seed")
        .drop(columns=["kind", "arm", "success", "time", "red"])
    )
    for k in arms[1:]:
        v = rand[rand.arm == k].set_index("seed")
        for metric in (
            ["success", "time"]
            if k in arms[4:7]
            else ["speed", "hits"] + (["red"] if k in arms[7:9] else [])
        ):
            table[k + "_" + metric] = v[metric]
    table.to_csv(out / "randmorph_24.csv")
    Path("physics_check.json").write_text(json.dumps(physics, indent=2))
    summary = []
    contrasts = []
    for group in ["Rand", "B", *names[1:]]:
        a = df[df.kind != "Rand"] if group == "B" else df[df.kind == group]
        b = {k: a[a.arm == k].reset_index(drop=True) for k in arms}
        for k, x in b.items():
            summary.append(
                dict(
                    group=group,
                    arm=k,
                    n=len(x),
                    motors=x.N.sum(),
                    matched=x.pair.sum(),
                    signed=x.correct.sum(),
                    mean_pair=(x.pair / x.N).mean(),
                    mean_signed=(x.correct / x.N).mean(),
                    speed=x.speed.mean(),
                    hits=x.hits.sum(),
                    one=x.one.mean(),
                    two=x.two.mean(),
                    down=x.down.mean(),
                    success=x.success.mean(),
                    time=x.time.mean(),
                    red=x.red.mean(),
                    retry=(x.retries > 0).sum(),
                )
            )
        for k, controls, metrics in [
            ("full", arms[1:4], ["speed"]),
            ("right", arms[5:7], ["success"]),
            ("flip", ["frozen"], ["speed", "red", "hits"]),
            ("lock", ["old"], ["speed", "hits"]),
        ]:
            family = []
            for ctrl in controls:
                for metric in metrics:
                    delta = (b[k][metric] - b[ctrl][metric]).to_numpy()
                    n = len(delta)
                    mu = delta.mean()
                    hw = stats.t.ppf(0.975, n - 1) * stats.sem(delta)
                    p = stats.ttest_1samp(delta, 0).pvalue if hw else float(mu == 0)
                    w = (
                        stats.wilcoxon(delta, method="asymptotic").pvalue
                        if delta.any()
                        else 1.0
                    )
                    exact = (
                        stats.binomtest(
                            int(sum(delta > 0)), int(sum(delta != 0))
                        ).pvalue
                        if metric == "success" and delta.any()
                        else 1.0
                    )
                    row = dict(
                        group=group,
                        arm=k,
                        control=ctrl,
                        metric=metric,
                        n=n,
                        delta=mu,
                        lo=mu - hw,
                        hi=mu + hw,
                        p=p,
                        w=w,
                        exact=exact if k == "right" else np.nan,
                        holm=np.nan,
                    )
                    contrasts.append(row)
                    if k in ("full", "flip") and metric != "hits":
                        family.append(row)
            high = 0
            for i, row in enumerate(sorted(family, key=lambda x: x["p"])):
                high = min(1, max(high, (len(family) - i) * row["p"]))
                row["holm"] = high
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "contrasts.csv", index=False)


if __name__ == "__main__":
    scores()
