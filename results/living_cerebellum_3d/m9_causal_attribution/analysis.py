import numpy as np, pandas as pd, json, itertools
from pathlib import Path
from scipy import stats

names = ["Worm5", "Tripod6", "Mantis7", "All"]
pairs = [(5, 2), (6, 2), (6, 5), (3, 2), (6, 3), (4, 1)]


def exact(x):
    # meet in middle on absolute paired differences
    l = r = np.array([0.0])
    for a, b in zip(x[:10], x[10:]):
        l = np.r_[l + a, l - a]
        r = np.r_[r + b, r - b]
    return float((abs(l[:, None] + r) >= abs(x.sum()) - 1e-13).mean())


def metrics(d):
    S = d["S"]
    L = d["L"]
    F = d["fault"]
    y = np.repeat(d["ref"][:800], 3, 1)
    e = ((S[..., 0] - y) ** 2).sum(-1, dtype=float) / np.tile(
        np.repeat([5, 6, 7], 12), 20
    )
    red = (abs(S[..., 0]) > 1.04 * 1.1162607669830322) | (
        S[..., 1] > 0.65 * 1.1162607669830322
    )
    r = (red * (F != 1)).sum(-1) / 2
    inv = L[:-1, :, 4] <= 0
    z = {}
    for k in range(4):
        i = k * 200
        for name, x in [("MSE", e), ("red", r), ("inv", inv)]:
            z[f"P{k + 1}_{name}"] = x[i : i + 200].mean(0)
        z[f"P{k + 1}_speed"] = (L[i + 200, :, 2] - L[i, :, 2]) / 4
        if k % 2:
            ok = (e <= 0.04) & (r == 0) & ~inv
            good = np.lib.stride_tricks.sliding_window_view(
                ok[i : i + 200], 10, axis=0
            ).all(-1)
            z[f"P{k + 1}_Trec"] = np.where(good.any(0), good.argmax(0), 200)
            z[f"P{k + 1}_miss"] = ~good.any(0)
    z["heal"] = e[300:400].mean(0)
    z["acute"] = e[600:650].mean(0)
    return z, np.stack([e, r]).reshape(2, 800, 240, 3).mean(2)


def primary(a, task, n, m, i, j):
    return int(
        task == 1
        and n == "All"
        and (i, j, m) in [(5, 2, "heal"), (6, 2, "acute"), (6, 5, "acute")]
    )


def analyze():
    rows = []
    curves = {}
    contacts = {}
    depths = []
    init = []
    for task, a, g in itertools.product([1, 2], [1, 2, 3], [1, 4]):
        d = dict(np.load(f"raw/T{task}A{a}C{g}.npz"))
        assert all(np.isfinite(v).all() for v in d.values())
        L = d["L"]
        depths.append(L[..., 0].max())
        init.append(L[0, :, 0].max())
        contacts[f"{task}_{a}_{g}"] = (
            L[1:, :, 1].reshape(800, 20, 3, 4, 3).sum((0, 1, 3)).astype(int).tolist()
        )
        z, c = metrics(d)
        curves[f"{task}_{a}_{g}"] = c
        values = np.stack(list(z.values()), -1).reshape(20, 3, 4, 3, -1).mean(2)
        for s, w in enumerate(values):
            for n, q in zip(names, [*w, w.mean(0)]):
                for h, row in enumerate(q):
                    rows.append([s + 101, task, a, n, g + h, *row])
    df = pd.DataFrame(rows, columns=["seed", "task", "a", "body", "c", *z])
    df.to_csv("results/per_seed.csv", index=False)
    np.savez("results/curves.npz", **curves)
    by = ["task", "a", "body"]
    df.groupby(by + ["c"])[list(z)].mean().to_csv("results/summary.csv")
    out = []
    crit = stats.t.ppf(0.975, 19)
    for (task, a, n), block in df.groupby(by):
        x = block.sort_values(["c", "seed"])[list(z)].values.reshape(6, 20, -1)
        for i, j in pairs:
            delta = x[i - 1] - x[j - 1]
            mu = delta.mean(0)
            se = delta.std(0, ddof=1) / np.sqrt(20)
            for m, y, e, v in zip(z, mu, se, delta.T):
                p = primary(a, task, n, m, i, j)
                tv = y / e if e else (0 if y == 0 else np.sign(y) * np.inf)
                out.append(
                    [
                        task,
                        a,
                        n,
                        m,
                        i,
                        j,
                        y,
                        y - crit * e,
                        y + crit * e,
                        tv,
                        2 * stats.t.sf(abs(tv), 19),
                        p,
                        exact(v) if p else np.nan,
                    ]
                )
    c = pd.DataFrame(
        out,
        columns=by
        + ["metric", "i", "j", "mean", "lo", "hi", "t", "p", "primary", "flip"],
    )
    order = c[c.primary == 1].sort_values("p")
    assert len(order) == 9
    c.loc[order.index, "holm"] = np.minimum(
        1, np.maximum.accumulate(order.p * np.arange(9, 0, -1))
    )
    c.to_csv("results/contrasts.csv", index=False)
    train = [json.loads(p.read_text()) for p in Path("raw").glob("*.json")]
    probe = np.load("raw/probe.npz")["logs"]
    audit = dict(
        ticks=6912000,
        backward=0,
        grad=0,
        nonfinite=0,
        initial=max(*init, probe[0, :, 0].max(), *[v["initial"] for v in train]),
        train_contacts=sum(v["contacts"] for v in train),
        probe_contacts=probe[:, :, 1].sum(),
        task_contacts=sum(np.sum(v) for v in contacts.values()).item(),
        by_task_sensor_group=contacts,
        depth_mm=1000
        * max(*depths, probe[:, :, 0].max(), *[v["depth"] for v in train]),
    )
    Path("results/audit.json").write_text(json.dumps(audit, indent=2))
    print(c[c.primary == 1].to_string(index=False))


if __name__ == "__main__":
    analyze()
