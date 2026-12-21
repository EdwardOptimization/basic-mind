from train import *
import math

ARMS = "ABCDE"
NAMES = [
    "RhoStar-1.0",
    "RhoStar-8413",
    "RhoStar-Evolved",
    "OpenLoop-20/80",
    "BestThermo-NoPlastic",
]
FIELDS = ["Quad8-front10", "Quad8-rear160", "Quad8-gain30", "Crawler6-40", "Hex12-170"]
DIRECTIONS = ["Forward", "Backward", "Left", "Right", "SpinL", "SpinR"]
HEX = "../e2_formal_three_arenas/raw/hex12.xml"
WINDOWS = [10, 20, 40, 60, 70, 270, 330]


def unlock():
    check("initial sources training frozen")
    winners = [
        row
        for row in csv.DictReader(open("results/selection.csv"))
        if int(row["winner"])
    ]
    assert "".join(row["arm"] for row in winners) == "ABCD"
    genes = np.zeros((4, 61), "f")
    for i, a in enumerate("ABCD"):
        dna = np.fromfile("raw/" + a + ".f32", "f")
        assert dna.size == 60 + (a == "C")
        genes[i, : dna.size] = dna
    best = 1 if float(winners[1]["score"]) >= float(winners[2]["score"]) else 2
    assert ("来源为 " + ARMS[best]) in Path("LOCK.md").read_text()
    return best, genes


def mathcheck(lib):
    out = np.zeros(9)
    lib.mathcheck.restype = None
    lib.mathcheck(*ptr(out))
    return dict(
        zip(
            "permutation_max odd_max drift_max pose_mirror_max pose_min_response y1 y2 y4 y5".split(),
            out.tolist(),
        )
    )


def simulate(lib):
    best, genes = unlock()
    assert Path("raw/unsealed.json").exists() and json.load(open("raw/unsealed.json"))[
        "hex"
    ] == digest(HEX)
    seeds = range(8101, 8133)
    inp = [streams(s, 330) for s in seeds]
    noise, wind = map(np.stack, zip(*inp))
    del inp
    angles = np.stack([rng(70000 + s).uniform(-np.pi, np.pi, 2048) for s in seeds])
    goals = np.stack([np.cos(angles), np.sin(angles)], -1)
    shape = (32, 5, 5)
    uk, logs, rec, nav, tm = [
        np.empty(shape + tail) for tail in [(3,), (330, 11), (6, 7), (4,), (16500,)]
    ]
    lib.exams.restype = None
    lib.exams(32, best, *ptr(genes, noise, wind, goals, uk, logs, rec, nav, tm))
    for x in (uk, logs, rec, nav, tm):
        assert np.isfinite(x).all()
    assert np.array_equal(logs[:, best, :, :60], logs[:, 4, :, :60])
    assert np.array_equal(
        logs[:, :, :3, :60], np.repeat(logs[:, :, :1, :60], 3, axis=2)
    )
    assert np.all(uk[..., 2] == 0)
    return dict(uk=uk, logs=logs, rec=rec, nav=nav), np.percentile(tm, 99, axis=(0, 3))


def meanof(x):
    return float(np.mean(x)) if x.size else None


def split(x):
    var = x[..., 7]
    fr = x[..., 8].astype(bool)
    return dict(
        sigma2=float(var.mean()),
        frontier_frac=float(fr.mean()),
        practice_sigma2=meanof(var[~fr]),
        frontier_sigma2=meanof(var[fr]),
    )


def exports(uk, logs, rec, nav):
    cov = []
    task = []
    way = []
    for s, a, f in np.ndindex(32, 5, 5):
        key = dict(seed=s + 8101, arm=ARMS[a], arena=FIELDS[f])
        trace = logs[s, a, f]
        for t in WINDOWS:
            x = trace[t - 1]
            window = trace[t - 10 : t]
            cov.append(
                dict(
                    **key,
                    sec=t,
                    rho=x[4],
                    V3=x[5],
                    K=x[4] * x[5],
                    M=int(x[6]),
                    **split(window),
                    rho10=window[:, 4].mean(),
                    K10=(window[:, 4] * window[:, 5]).mean(),
                    upright10=window[:, 3].mean(),
                    U=uk[s, a, f, 0],
                    K_half=uk[s, a, f, 1],
                )
            )
        for j, (x, y, z, up, cos, err, hit) in enumerate(rec[s, a, f]):
            task.append(
                dict(
                    **key,
                    direction=DIRECTIONS[j],
                    x=x,
                    y=y,
                    z=z,
                    upright=int(up),
                    cosine=cos,
                    error=err,
                    hit=int(hit),
                )
            )
        speed, caps, up, p = nav[s, a, f]
        way.append(
            dict(**key, mm_s=speed, captures=int(caps), upright=int(up), passed=int(p))
        )
    return {
        "blind_coverage": cov,
        "blind_ondemand": task,
        "blind_zeroshot_waypoint": way,
    }


def seed_metrics(uk, logs, rec, nav):
    # Sample unit is one seed: average over five fields and all ticks within window.
    def avg(x, t):
        return x[..., t - 10 : t].mean((2, 3))

    rho = logs[..., 4]
    k = rho * logs[..., 5]
    v = logs[..., 7]

    def ratio(t):
        den = avg(v, 60)
        return np.divide(avg(v, t), den, out=np.full_like(den, np.nan), where=den > 0)

    return dict(
        K_half=uk[..., 1].mean(2),
        K270=k[..., 269].mean(2),
        quiet=ratio(10),
        wake=ratio(70),
        rho_drop=avg(rho, 60) - avg(rho, 70),
        rho_recovery=avg(rho, 270) - avg(rho, 70),
        K_recovery=avg(k, 270) - avg(k, 70),
        cosine=rec[..., 4].mean((2, 3)),
        error=rec[..., 5].mean((2, 3)),
        hit=rec[..., 6].mean((2, 3)),
        mm_s=nav[..., 0].mean(2),
        passed=nav[..., 3].mean(2),
        captures=nav[..., 1].mean(2),
    )


def wilcoxon(d):
    if not np.isfinite(d).all():
        return 0, 0, 0, 1.0
    x = d[d != 0]
    a = abs(x)
    ranks = [int(1 + 2 * (a < z).sum() + (a == z).sum()) for z in a]
    plus = sum(t for t, z in zip(ranks, x) if z > 0)
    minus = sum(ranks) - plus
    counts = [1]
    for t in ranks:
        counts = [p + q for p, q in zip(counts + [0] * t, [0] * t + counts)]
    return (
        len(x),
        plus / 2,
        minus / 2,
        min(1.0, 2 * sum(counts[: min(plus, minus) + 1]) / 2 ** len(x)),
    )


def comparisons(metrics, best):
    rows = []
    for name, x in metrics.items():
        for i, j in [(1, 0), (2, 0), (1, 3), (2, 3), (2, 1), (best, 4)]:
            d = x[:, i] - x[:, j]
            n, wp, wm, p = wilcoxon(d)
            rows.append(
                dict(
                    metric=name,
                    pair=ARMS[i] + "-" + ARMS[j],
                    n=32,
                    nonzero=n,
                    mean_delta=float(d.mean()),
                    median_delta=float(np.median(d)),
                    Wplus=wp,
                    Wminus=wm,
                    p_exact=p,
                    p_holm=0.0,
                    reject=False,
                )
            )
    assert len(rows) == 78
    running = 0
    for i, row in enumerate(sorted(rows, key=lambda x: x["p_exact"])):
        running = min(1.0, max(running, (78 - i) * row["p_exact"]))
        row.update(p_holm=running, reject=running <= 0.05)
    return rows


def gates(metrics, rows, best, logs, rec, nav):
    def win(name, j, i=best):
        row = next(
            r
            for r in rows
            if r["metric"] == name and r["pair"] == ARMS[i] + "-" + ARMS[j]
        )
        sign = -1 if name == "error" else 1
        return bool(
            row["reject"]
            and sign * row["mean_delta"] > 0
            and sign * (row["Wplus"] - row["Wminus"]) > 0
        )

    frontier = logs[:, best, ..., 8].mean()
    g1 = 0 < frontier < 1 and all(win(m, j) for m in ("K_half", "K270") for j in [0, 3])
    g2 = all(
        np.median(metrics[m][:, best]) > threshold
        for m, threshold in zip(
            ["quiet", "wake", "rho_drop", "rho_recovery", "K_recovery"], [1, 1, 0, 0, 0]
        )
    ) and win("K_recovery", 4)
    g3 = (
        all(win(m, j) for m in ["hit", "passed"] for j in [3, 4])
        and rec[:, best, 4, :, 6].mean() > 0
        and nav[:, best, 4, 3].mean() > 0
    )
    return dict(
        growth=bool(g1),
        relearning=bool(g2),
        transfer=bool(g3),
        overall=bool(g1 and g2 and g3),
        evolved_over_8413=all(win(m, 1, 2) for m in ["K_half", "K270"]),
    )


def summary(best, data, metrics, rows):
    logs = data["logs"]
    rec = data["rec"]
    nav = data["nav"]
    uk = data["uk"]
    selection = list(csv.DictReader(open("results/selection.csv")))
    evo = list(csv.DictReader(open("results/evolution.csv")))
    rep = []
    for i in "01":
        r = max(
            [row for row in selection if row["arm"] == "C" and row["rep"] == i],
            key=lambda r: float(r["score"]),
        )
        final = next(
            row
            for row in evo
            if row["gen"] == "140" and row["arm"] == "C" and row["rep"] == i
        )
        rep.append(
            dict(
                rep=int(i),
                final_mean_star=float(final["mean_star"]),
                best_kind=r["kind"],
                best_star=float(r["rho_star"]),
                best_score=float(r["score"]),
                champion=bool(int(r["winner"])),
            )
        )
    s = dict(
        best=ARMS[best],
        gates=gates(metrics, rows, best, logs, rec, nav),
        L=json.load(open("raw/calibration.json"))["L"],
        evolved=rep,
        arms={},
        family_size=len(rows),
        rejections=sum(row["reject"] for row in rows),
    )
    for a, name in enumerate(ARMS):
        l = logs[:, a]
        r = rec[:, a]
        n = nav[:, a]
        w = next(
            row
            for row in selection
            if row["arm"] == ARMS[best if a == 4 else a] and int(row["winner"])
        )
        m = dict(
            name=NAMES[a],
            rep=int(w["rep"]),
            kind=w["kind"],
            star=float(w["rho_star"]) if w["rho_star"] else None,
            val_score=float(w["score"]) if a != 4 else None,
            U=float(uk[:, a, :, 0].mean()),
            upright=float(l[..., 3].mean()),
            full_upright=float((uk[:, a, :, 0] == 2).mean()),
            **split(l),
        )
        m["mean"] = {k: float(x[:, a].mean()) for k, x in metrics.items()}
        m["median"] = {k: float(np.median(x[:, a])) for k, x in metrics.items()}
        m["snapshots"] = {}
        for t in WINDOWS:
            x = l[:, :, t - 1]
            y = l[:, :, t - 10 : t]
            m["snapshots"][str(t)] = dict(
                rho=float(x[..., 4].mean()),
                V3=float(x[..., 5].mean()),
                M=float(x[..., 6].mean()),
                K=float((x[..., 4] * x[..., 5]).mean()),
                rho10=float(y[..., 4].mean()),
                K10=float((y[..., 4] * y[..., 5]).mean()),
                **split(y),
            )
        m["directions"] = {
            k: dict(
                cosine=float(r[:, :, j, 4].mean()),
                error=float(r[:, :, j, 5].mean()),
                hit=float(r[:, :, j, 6].mean()),
            )
            for j, k in enumerate(DIRECTIONS)
        }
        m["arenas"] = {
            k: dict(
                K_half=float(uk[:, a, f, 1].mean()),
                K270=float((l[:, f, 269, 4] * l[:, f, 269, 5]).mean()),
                hit=float(r[:, f, :, 6].mean()),
                cosine=float(r[:, f, :, 4].mean()),
                error=float(r[:, f, :, 5].mean()),
                mm_s=float(n[:, f, 0].mean()),
                passed=float(n[:, f, 3].mean()),
                captures=float(n[:, f, 1].mean()),
            )
            for f, k in enumerate(FIELDS)
        }
        s["arms"][name] = m
    return s


def run():
    best, genes = unlock()
    assert not Path("raw/unsealed.json").exists()
    check("exam")
    write(
        "raw/unsealed.json",
        dict(
            utc=stamp(),
            frozen=digest("frozen.sha256"),
            exam=digest("exam.sha256"),
            hex=digest(HEX),
        ),
    )
    lib = ct.CDLL("./tmp/exam.so")
    tests = mathcheck(lib)
    print(stamp(), "opened after freeze", best, tests, flush=True)
    data, tm = simulate(lib)
    np.savez_compressed("raw/blind.npz", **data)
    write(
        "raw/latency.json", dict(ms_p99=tm.tolist(), max_ms=float(tm.max()), math=tests)
    )
    for name, rows in exports(**data).items():
        table("results/" + name + ".csv", rows)
    metrics = seed_metrics(**data)
    rows = comparisons(metrics, best)
    table("results/paired_holm.csv", rows)
    s = summary(best, data, metrics, rows)
    write("results/summary.json", s)
    print(stamp(), s["gates"], tm.max(), flush=True)


if __name__ == "__main__":
    run()
