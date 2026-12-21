import runtime
import csv, json, math
from pathlib import Path
import numpy as np
from pipeline import arms, fields, directions, dump

tests = [
    "free",
    "greenhouse",
    "interaction",
    "B-A",
    "D-C",
    "C-A",
    "D-B",
    "B-B_NoPlastic",
    "D-D_NoPlastic",
]
weights = np.array(
    [
        [-0.5, 0.5, -0.5, 0.5, 0, 0],
        [-0.5, -0.5, 0.5, 0.5, 0, 0],
        [1, -1, -1, 1, 0, 0],
        [-1, 1, 0, 0, 0, 0],
        [0, 0, -1, 1, 0, 0],
        [-1, 0, 1, 0, 0, 0],
        [0, -1, 0, 1, 0, 0],
        [0, 1, 0, 0, -1, 0],
        [0, 0, 0, 1, 0, -1],
    ]
)
windows = {
    "initial": (0, 10),
    "storm": (20, 40),
    "pre": (50, 60),
    "wake": (60, 70),
    "late": (260, 270),
    "repair": (320, 330),
}


def signed(x):
    if not np.isfinite(x).all():
        return 0, 0.0, 0.0, 1.0
    a = x[x != 0]
    n = len(a)
    vals, idx, num = np.unique(abs(a), return_inverse=True, return_counts=True)
    r = (2 * np.cumsum(num) - num + 1)[idx]
    plus = int(r[a > 0].sum())
    minus = int(r.sum()) - plus
    h = min(plus, minus)
    ways = np.zeros(h + 1, dtype="int64")
    ways[0] = 1
    for k in r:
        if k <= h:
            ways[k:] += ways[:-k]
    return n, plus / 2, minus / 2, min(1.0, 2 * int(ways.sum()) / 2**n)


def statistics(metrics):
    rows = []
    for name, (y, den) in metrics.items():
        for test, w in zip(tests, weights):
            d = (w[:, None] * y).sum(0) / den
            n, plus, minus, p = signed(d)
            rows.append(
                dict(
                    metric=name,
                    contrast=test,
                    n_nonzero=n,
                    mean=d.mean(),
                    median=np.median(d),
                    Wplus=plus,
                    Wminus=minus,
                    p=p,
                )
            )
    assert len(rows) == 90
    level = 0.0
    for i, r in enumerate(sorted(rows, key=lambda r: r["p"])):
        level = max(level, min(1.0, r["p"] * (len(rows) - i)))
        r["holm"] = level
        r["reject"] = int(level <= 0.05)
        r["direction"] = (
            int(np.sign(r["mean"]))
            if level <= 0.05 and (r["Wplus"] - r["Wminus"]) * r["mean"] > 0
            else 0
        )
    return rows


def write(name, rows):
    with open("results/" + name + ".csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def analyze(scores, r, p):
    recall = p[..., :42].reshape(6, 32, 5, 6, 7)
    up = r[..., 3]
    rho = r[..., 4]
    V = r[..., 5]
    K = rho * V
    var = r[..., 7]
    drive = r[..., 10]
    cmd = r[..., 14]
    series = dict(
        up=up,
        rho_obs=rho,
        rho_cmd=cmd,
        V=V,
        K_obs=K,
        var=var,
        drive=drive,
        frontier=r[..., 8],
        M=r[..., 6],
    )
    win = {
        key + "_" + w: y[..., lo:hi].mean(-1)
        for key, y in series.items()
        for w, (lo, hi) in windows.items()
    }
    levels = {
        key + "_" + str(t): y[..., t - 1]
        for key, y in series.items()
        if key not in ["up", "var", "drive", "frontier"]
        for t in [20, 40, 60, 70, 270, 330]
    }
    diag = dict(
        upright=up.mean(-1),
        storm_survival=up[..., 20:40].min(-1),
        all_upright=up.min(-1),
        K_late=scores[..., 1],
        **levels,
        **win,
    )
    for k in ["rho_obs", "rho_cmd", "K_obs", "drive", "var"]:
        diag[k + "_recovery"] = win[k + "_late"] - win[k + "_wake"]
        diag[k + "_shock"] = win[k + "_wake"] - win[k + "_pre"]

    def ratio(w):
        den = win["var_pre"].mean(-1)
        return np.divide(
            win["var_" + w].mean(-1), den, out=np.full_like(den, np.nan), where=den != 0
        )

    metrics = dict(
        hit=(recall[..., 6].sum((2, 3)), 30),
        cosine=(recall[..., 3].mean((2, 3)), 1),
        spin_hit=(recall[..., 4:, 6].sum((2, 3)), 10),
        waypoint_pass=(p[..., 45].sum(2), 5),
        waypoint_mm_s=(p[..., 42].mean(2), 1),
        hex_pass=(p[:, :, 4, 45], 1),
        upright=(up.sum((2, 3)), 1650),
        K_obs_270=(K[..., 269].mean(2), 1),
        wake_ratio=(ratio("wake"), 1),
        quiet_ratio=(ratio("initial"), 1),
    )
    rows = statistics(metrics)
    write("paired_holm", rows)
    coverage = []
    rec = []
    wp = []
    paired = []
    for i, k in np.ndindex(6, 32):
        paired.append(
            dict(
                arm=arms[i],
                seed=k + 8101,
                **{key: y[i, k] / d for key, (y, d) in metrics.items()},
            )
        )
        for j in range(5):
            base = dict(arm=arms[i], seed=k + 8101, arena=fields[j])
            coverage.append(
                dict(**base, **{key: y[i, k, j] for key, y in diag.items()})
            )
            for d, name in enumerate(directions):
                x = recall[i, k, j, d]
                rec.append(
                    dict(
                        **base,
                        direction=name,
                        x=x[0],
                        y=x[1],
                        spin=x[2],
                        cosine=x[3],
                        error=x[4],
                        upright=x[5],
                        hit=x[6],
                    )
                )
            x = p[i, k, j]
            wp.append(
                dict(**base, mm_s=x[42], captures=x[43], upright=x[44], passed=x[45])
            )
    for name, data in [
        ("blind_coverage", coverage),
        ("blind_ondemand", rec),
        ("blind_zeroshot_waypoint", wp),
        ("paired_seeds", paired),
    ]:
        write(name, data)

    def rm(x):
        return dict(
            zip(
                ["cosine", "error", "upright", "hit"],
                x[..., 3:].reshape(-1, 4).mean(0).tolist(),
            )
        )

    def wm(x):
        return dict(
            mm_s=x[..., 42].mean(),
            captures=x[..., 43].mean(),
            total_captures=int(x[..., 43].sum()),
            upright=x[..., 44].mean(),
            passed=x[..., 45].mean(),
        )

    result = {}
    for i, name in enumerate(arms):
        m = {k: y[i].mean() / d for k, (y, d) in metrics.items()}
        med = {k: np.median(y[i]) / d for k, (y, d) in metrics.items()}
        med.update(
            {
                k: np.median(y[i].mean(1))
                for k, y in diag.items()
                if "recovery" in k or "shock" in k
            }
        )
        result[name] = dict(
            mean=m,
            median=med,
            diagnostics={k: y[i].mean() for k, y in diag.items()},
            recall=rm(recall[i]),
            directions={n: rm(recall[i, :, :, j]) for j, n in enumerate(directions)},
            waypoint=wm(p[i]),
            per_arena={
                n: dict(
                    recall=rm(recall[i, :, j]),
                    waypoint=wm(p[i, :, j]),
                    storm=diag["storm_survival"][i, :, j].mean(),
                    upright=up[i, :, j].mean(),
                )
                for j, n in enumerate(fields)
            },
        )
    summary = dict(
        n=32,
        unit="paired seed",
        holm_family=90,
        rejected=sum(x["reject"] for x in rows),
        arms=result,
    )
    dump("results/summary.json", summary)
    curves = []
    for i, name in enumerate(arms):
        means = {k: y[i].mean((0, 1)) for k, y in series.items()}
        for t in range(330):
            curves.append(
                dict(arm=name, end_s=t + 1, **{k: y[t] for k, y in means.items()})
            )
    write("curves", curves)
