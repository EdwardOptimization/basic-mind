from run_s0 import *
import pandas as pd
from scipy import stats


def hit(z):
    a = z[:4500].reshape(-1, 150).mean(1)
    ok = a < 0.8 * a[0]
    return next((i * 150 for i in range(1, 29) if ok[i] and ok[i + 1]), 4500)


def metrics(path):
    b, j, s = map(int, path.stem.split("_"))
    z = np.load(path)
    y = z["trace"]
    cost, r, mse, u, ns, k, e, sl, learn = y.T
    c, gate, activity = z["snap"][179]
    order = np.argsort(activity)
    first = cost[3900:4500]
    pred, control = hit(mse), hit(cost)
    return dict(
        body=BODIES[b],
        arm=ARMS[j],
        seed=s,
        early=cost[:600].mean(),
        S1=first.mean(),
        S2=cost[4500:5250].mean(),
        degradation=cost[4500:5250].mean() - first.mean(),
        S3=cost[6900:7500].mean(),
        S4=cost[7500:7600].mean(),
        return_gap=cost[7500:7600].mean() - first.mean(),
        drop=cost[5250:5550].mean(),
        reach=(first < 0.08).mean() if not b else -1,
        redline=r[3900:4500].mean(),
        duty0=u[:600].mean(),
        duty1=u[3900:4500].mean(),
        sleep=sl[3900:4500].mean() if j != 4 else 1.0,
        duty3=u[5250:5550].mean(),
        duration=u.sum(),
        online_ms=learn.sum() / 1e6,
        latency=ns.mean() / 1e6,
        p99=np.percentile(ns, 99) / 1e6,
        peak=ns.max() / 1e6,
        pred=pred,
        control=control,
        lag=control - pred,
        mse0=mse[:600].mean(),
        mse1=mse[3900:4500].mean(),
        c=c.mean(),
        hard=(c > 0.9).mean(),
        soft=(c < 0.6).mean(),
        spread=c.std(),
        gap=c[order[:32]].mean() - c[order[-32:]].mean(),
        gate=gate.mean(),
        silent=(gate < 0.1).mean(),
        slots=k[-1],
    )


def pairs(df):
    for b in BODIES:
        a = [df[(df.body == b) & (df.arm == j)].sort_values("seed") for j in ARMS]

        def v(i, m):
            return a[i][m].to_numpy()

        for i in (0, 1):
            for label, m, j in [("C1", "S1", 5), ("C4", "S3", 4)] + [
                ("C3", m, j) for m in ("degradation", "S4") for j in (2, 3)
            ]:
                yield (b, label, ARMS[i], ARMS[j], m), v(j, m) - v(i, m)
            for label, m, d in [
                ("C1", "sleep_duty", v(i, "duty0") - v(i, "duty1")),
                ("C2", "lag", v(i, "lag")),
                ("C2", "spread", v(i, "spread") - 0.05),
                ("C2", "gap", v(i, "gap")),
            ]:
                yield (b, label, ARMS[i], "within", m), d
        for m in ["S1", "S2", "S3", "S4"]:
            yield (b, "Bonus", ARMS[0], ARMS[1], m), v(1, m) - v(0, m)


def tables():
    df = pd.DataFrame(map(metrics, sorted(Path("raw").glob("*.npz"))))
    out = []
    for key, d in pairs(df):
        mean = d.mean()
        se = stats.sem(d)
        margin = stats.t.ppf(0.975, 7) * se
        p = stats.ttest_1samp(d, 0).pvalue if se else float(mean == 0)
        w = (
            stats.wilcoxon(d, method="exact").pvalue
            if np.all(d) and len(set(abs(d))) == 8
            else stats.wilcoxon(
                d, method=stats.PermutationMethod(n_resamples=np.inf)
            ).pvalue
            if d.any()
            else 1.0
        )
        out.append([*key, mean, mean - margin, mean + margin, p, w])
    co = pd.DataFrame(
        out, columns="body claim arm against metric delta lo hi p wilcoxon".split()
    )
    for field in ["p", "wilcoxon"]:
        a = co[field].sort_values()
        co[field + "_holm"] = (a * np.arange(len(a), 0, -1)).cummax().clip(upper=1)
    return dict(
        per_seed=df,
        summary=df.drop(columns="seed").groupby(["body", "arm"]).mean().reset_index(),
        emergence=df[
            "body arm seed pred control lag mse0 mse1 c hard soft spread gap gate silent slots".split()
        ],
        contrasts=co,
    )


if __name__ == "__main__":
    check()
    for name, df in tables().items():
        df.to_csv("results/" + name + ".csv", index=False)
