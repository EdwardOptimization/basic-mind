from pathlib import Path
import numpy as np, csv, json, math, itertools
from scipy.stats import binomtest, rankdata
from run import tests, arms

R = Path("results")


def write(name, rows):
    with (R / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0, c - d), min(1, c + d)]


def signed_rank(diff):
    d = diff[diff != 0]
    if not d.size:
        return 1.0
    rank = rankdata(abs(d))
    v = abs(np.sign(d) @ rank)
    return float(
        np.mean(
            np.abs(np.array(list(itertools.product([-1, 1], repeat=len(d)))) @ rank)
            >= v
        )
    )


def paired(ok, speed):
    rows = []
    for j, t in enumerate(tests[:4]):
        for a in range(1, 4):
            w = int(np.sum(ok[0, j] & ~ok[a, j]))
            l = int(np.sum(ok[a, j] & ~ok[0, j]))
            delta = speed[0, j] - speed[a, j]
            for metric, p in [
                ("McNemar", binomtest(w, w + l).pvalue if w + l else 1.0),
                ("Wilcoxon", signed_rank(delta)),
            ]:
                rows.append(
                    dict(
                        test=t,
                        control=arms[a],
                        metric=metric,
                        wins=w,
                        losses=l,
                        mean_delta=float(delta.mean()),
                        p=float(p),
                    )
                )
    prev = 0
    for k, r in enumerate(sorted(rows, key=lambda r: r["p"])):
        r["holm"] = prev = min(1.0, max(prev, (len(rows) - k) * r["p"]))
    return rows


def diagnostic(tasks, times, diag):
    rows = []
    for (s, j, a), d in zip(tasks, diag):
        n = 8 if j < 3 else 6
        bad = np.array([bool([10, 160, 170, 40, 32][j] >> i & 1) for i in range(n)])
        for t, q in zip(times, d):
            J, H = q[:96].reshape(2, 8, 6)[:, :n, :]
            norm = np.linalg.norm(J, axis=1)

            def vol(A):
                return 0.5 * np.linalg.slogdet(np.eye(6) + 100 * A.T @ A)[1] / np.log(2)

            denom = np.linalg.norm(J) * np.linalg.norm(H)
            rows.append(
                dict(
                    test=tests[j],
                    seed=s,
                    sec=t // 50,
                    cos=float((J * H).sum() / denom) if denom else "",
                    D=vol(J),
                    D_fd=vol(H),
                    ratio=norm[bad].mean() / norm[~bad].mean(),
                    affected=norm[bad].mean(),
                    other=norm[~bad].mean(),
                    mix=q[96],
                    angle=q[97],
                )
            )
    return rows


def analyze():
    z = np.load(R / "dev.npz")
    raw = z["raw"]
    st = z["stats"]
    tasks = z["tasks"]
    rows = []
    for (s, j, a), x, m in zip(tasks, raw, st):
        speed = lambda l, r: float(x[l:r, 0].mean() * 20.0)
        v = speed(270, 300)
        low = x[:, 2].min()
        cap = int(x[270:300, 1].sum())
        ok = int(low > 0 and v >= 40)
        rows.append(
            dict(
                test=tests[j],
                seed=s,
                arm=arms[a],
                mask=[10, 160, 0, 40, 32][j],
                health=speed(10, 30),
                health_caps=int(x[10:30, 1].sum()),
                storm=speed(30, 60),
                pre_low=x[:60, 2].min(),
                early=speed(60, 90),
                late=speed(240, 270),
                pure=v,
                pure_caps=cap,
                repair=speed(300, 330),
                repair_low=x[300:, 2].min(),
                low=low,
                sublow=x[:, 3].min(),
                ok=ok,
                with_capture=int(ok and cap > 0),
                actual_xy=1000 * x[270:300, 8].mean(),
                sat_fraction=x[270:300, 9].mean(),
                dead_q_max=x[270:300, 10].max(),
                dead_q_early=x[60:90, 10].max(),
                mean_up=x[270:300, 13].mean(),
                checks=int(x[:, 4].sum()),
                fits=int(x[:, 5].sum()),
                macro=int(x[:, 6].sum()),
                pulses=int(x[:, 7].sum()),
                torque=m[0],
                clock=m[1],
                p99_ms=m[2],
                adapt_p99_ms=m[3],
            )
        )
    write("per_seed.csv", rows)
    d = diagnostic(tasks, z["times"], z["diag"])
    write("diagnostics.csv", d)

    def field(k):
        return np.array([r[k] for r in rows]).reshape(4, 5, 8)

    ok = field("ok").astype(bool)
    speed = field("pure")
    pairs = paired(ok, speed)
    write("paired.csv", pairs)
    counts = ok.sum(2)
    total = counts[:, :4].sum(1)
    health = field("health")[0, [0, 3]].mean(1)
    up = (field("pre_low")[0, [0, 3]] > 0).sum(1)
    boot = np.random.default_rng(454).integers(8, size=(50000, 8))
    summary = dict(
        phase="dev",
        blind_opened=False,
        health_mm_s=health.tolist(),
        pre_upright=up.tolist(),
        core_order=tests[:4],
        arms={},
        holm_family=24,
        min_holm=min(i["holm"] for i in pairs),
    )
    for k, a in enumerate(arms):
        ci = np.quantile(ok[k, :4].mean(0)[boot].mean(1), [0.025, 0.975])
        by = {}
        for j, t in enumerate(tests):
            by[t] = dict(
                ok=int(counts[k, j]),
                n=8,
                wilson95=wilson(int(counts[k, j]), 8),
                with_capture=int(field("with_capture")[k, j].sum()),
                upright=int((field("low")[k, j] > 0).sum()),
                repair_up=int((field("repair_low")[k, j] > 0).sum()),
                **{
                    key: float(field(key)[k, j].mean())
                    for key in [
                        "early",
                        "late",
                        "pure",
                        "repair",
                        "actual_xy",
                        "pure_caps",
                        "sat_fraction",
                        "dead_q_max",
                        "dead_q_early",
                    ]
                },
            )
        summary["arms"][a] = dict(
            success=int(total[k]), n=32, cluster95=ci.tolist(), tests=by
        )
    summary["gate1_science"] = dict(
        health=bool(min(health) >= 80 and min(up) >= 7),
        absolute=bool(total[0] >= 20),
        vs_frozen=bool(total[0] - total[1] >= 4),
        vs_shuffle=bool(total[0] - total[2] >= 4),
    )
    summary["release"] = (
        False
        if not all(summary["gate1_science"].values())
        else "requires independent audit"
    )
    (R / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(summary["gate1_science"], total, summary["min_holm"])


if __name__ == "__main__":
    analyze()
