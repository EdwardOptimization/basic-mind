from run_l1e import *
from scipy import stats
import pandas as pd, itertools

R = Path("results")


def compute(ind=False):
    rows = []
    probes = []
    for s in range(101, 111):
        for k, name in enumerate(arms):
            with np.load(f"raw/{s}_{k}.npz") as data:
                l = data["log"]
                p = data["probe"]
                if k == 0:
                    ref = data["xi"]
                    gate = l[3000:15000, 3]
                if k in (1, 3):
                    assert np.array_equal(ref, data["xi"]) and np.array_equal(
                        gate, l[3000:15000, 3]
                    )
            assert not l[:1500, 3].any() and not l[:1500, 6].any() and l[:1500, 2].all()
            assert l[:, 5].max() < 0.026 and np.percentile(l[:, 4], 99) < 1e6
            row = dict(seed=s, arm=name)
            for label, (a, b) in stages.items():
                y = l[50 * a : 50 * b]
                row.update(
                    {
                        label + "_v": 1000 * y[:, 0].mean(),
                        label + "_c": int(y[:, 1].sum()),
                        label + "_up": y[:, 2].mean(),
                    }
                )
            snap = np.flatnonzero(l[15000:, 3])
            wake = np.flatnonzero(l[3000:15000, 3])
            row.update(
                climb=row["late_v"] - row["early_v"],
                snap_ms=int(20 * (1 + snap[-1])) if len(snap) else 0,
                wake_ms=int(wake[0] * 20) if len(wake) else -1,
                false_wake=int(l[1500:3000, 3].any()),
                p99_ms=np.percentile(l[:, 4], 99) / 1e6,
                pen_mm=1000 * l[:, 5].max(),
                updates=int(np.count_nonzero(l[:, 6])),
            )
            rows.append(row)
            probes.append(
                dict(
                    seed=s,
                    arm=name,
                    pre=row["healthy_v"],
                    post=1000 * p[0],
                    exact=int(p[1]),
                )
            )
    df = pd.DataFrame(rows)
    summary = df.drop(columns="seed").groupby("arm", sort=False).mean().reset_index()
    effects = []

    def add(a, b, label):
        x = df[df.arm == arms[a]][label].values.copy()
        if b != None:
            x -= df[df.arm == arms[b]][label].values
        mean = x.mean()
        se = stats.sem(x)
        ci = stats.t.ppf(0.975, 9) * se
        t = (
            1
            if not se and not mean
            else (0 if not se else stats.ttest_1samp(x, 0).pvalue)
        )
        if ind and se:
            t = 2 * stats.t.sf(abs(mean) / se, 9)
        z = x[x != 0]
        r = stats.rankdata(abs(z))
        if ind:
            dist = np.array([1])
            for rank in r:
                n = int(2 * rank)
                dist = np.pad(dist, (0, n)) + np.pad(dist, (n, 0))
            w = dist[
                abs(np.arange(len(dist)) - sum(r)) >= abs(r @ np.sign(z))
            ].sum() / 2 ** len(z)
        else:
            w = np.mean(
                [
                    abs(r @ np.array(sign)) >= abs(r @ np.sign(z))
                    for sign in itertools.product([-1, 1], repeat=len(r))
                ]
            )
        effects.append(
            dict(
                arm=arms[a],
                vs=arms[b] if b != None else "early",
                metric=label,
                effect=mean,
                low=mean - ci,
                high=mean + ci,
                t=t,
                w=w,
            )
        )

    for a in (0, 1):
        for b in (3, 4, 2):
            for label in ("late_v", "late_c"):
                add(a, b, label)
        add(a, None, "climb")
    for label in ("late_v", "late_c"):
        add(0, 1, label)
    e = pd.DataFrame(effects)
    p = e[["t", "w"]].values.flatten()
    order = p.argsort()
    adj = p.copy()
    if ind:
        for i, v in enumerate(p):
            adj[i] = min(1, max(u * (p >= u).sum() for u in p if u <= v))
    else:
        adj[order] = np.minimum(
            1, np.maximum.accumulate(p[order] * np.arange(32, 0, -1))
        )
    e[["holm_t", "holm_w"]] = adj.reshape(-1, 2)
    e["significant"] = adj.reshape(-1, 2).max(1) <= 0.05
    return dict(
        per_seed=df, summary=summary, matched_probe=pd.DataFrame(probes), contrasts=e
    )


if __name__ == "__main__":
    for key, val in compute().items():
        val.to_csv(R / (key + ".csv"), index=False)
        if key in ("summary", "contrasts"):
            print(val.round(4).to_string(index=False))
