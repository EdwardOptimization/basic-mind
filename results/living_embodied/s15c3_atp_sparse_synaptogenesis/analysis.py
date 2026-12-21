import env
from exam import new, old, R, arms, fields, csvtext, dump, check
import numpy as np
from scipy.stats import rankdata, binomtest
import csv, math
from pathlib import Path

pairs = [(new[0], a) for a in [old[2], old[0], old[1], new[1]]]
bodies = {
    "Quad8": (8, fields[:3]),
    "Crawler6": (6, fields[3:5]),
    "Hex12": (12, fields[5:6]),
    "ABA": (8, ["ABA"]),
}
features = (
    [f"h{i // 2 + 1}{'I' if i % 2 else 'E'}" for i in range(16)]
    + "up gx gy gz wx wy wz vx vy vz z cos sin distance q dq u_prev mean_q mean_abs_q mean_dq".split()
)


def table(name):
    with (R / name).open() as f:
        return list(csv.DictReader(f))


def load(dev=False):
    rows = table("dev_single_per_seed.csv" if dev else "blind_per_seed.csv") + table(
        "dev_aba_per_seed.csv" if dev else "aba_per_seed.csv"
    )
    d = {(r["arm"], r["field"], int(r["seed"])): r for r in rows}
    seeds = range(8001, 8009) if dev else range(8101, 8133)
    assert len(d) == len(rows) == len(seeds) * (2 if dev else 5) * (6 if dev else 7)
    result = {}
    for a in new if dev else arms:

        def col(f, k):
            return np.array([float(d[a, f, s][k]) for s in seeds])

        def endpoint(f, p=""):
            return col(f, p + "success").astype(int), col(f, p + "read")

        e = {f: endpoint(f) for f in fields[: 5 if dev else 6]}
        for p in ["A1", "B", "A2"]:
            e["ABA_" + p] = endpoint("ABA", p + "_")
        e["ABA"] = (
            col("ABA", "success").astype(int),
            np.min([e["ABA_" + p][1] for p in ["A1", "B", "A2"]], axis=0),
        )
        for k in ["storm", "early", "up60"]:
            assert np.array_equal(col("mask40", k), col("mask32", k))
        v = col("mask40", "storm")
        e["storm"] = (v >= 80).astype(int), v
        c, v = [np.stack(z, axis=1) for z in zip(*[e[f] for f in fields[:4]])]
        e["core"] = c.ravel(), v.ravel()
        e["all4"] = c.min(1), v.min(1)
        e["cluster"] = c.sum(1), v.mean(1)
        result[a] = e
    return result


def signflip(d, ranks):
    d = d[d != 0]
    w = np.rint(rankdata(abs(d)) * 2 if ranks else abs(d)).astype(int)
    target = min(w[d > 0].sum(), w[d < 0].sum())
    ways = [1] + [0] * int(target)
    for x in w:
        for i in range(target, x - 1, -1):
            ways[i] += ways[i - x]
    return min(1.0, 2 * sum(ways) / 2 ** len(d))


def tests(data):
    rows = []
    for a, b in pairs:
        for f, (c, v) in data[a].items():
            o, w = data[b][f]
            d = c - o
            wins = int(sum(d > 0))
            losses = int(sum(d < 0))
            p = (
                signflip(d, False)
                if f == "cluster"
                else (binomtest(wins, wins + losses).pvalue if wins + losses else 1.0)
            )
            for test, pv in [
                ("cluster_sign" if f == "cluster" else "McNemar", p),
                ("Wilcoxon", signflip(v - w, True)),
            ]:
                rows.append(
                    dict(
                        left=a,
                        right=b,
                        endpoint=f,
                        n=len(d),
                        test=test,
                        left_count=int(c.sum()),
                        right_count=int(o.sum()),
                        wins=wins,
                        losses=losses,
                        mean_delta=float((v - w).mean()),
                        median_delta=float(np.median(v - w)),
                        p=float(pv),
                    )
                )
    assert len(rows) == 112
    running = 0.0
    for i, r in enumerate(sorted(rows, key=lambda r: r["p"])):
        running = max(running, min(1.0, (len(rows) - i) * r["p"]))
        r.update(holm=running, reject=int(running <= 0.05))
    return rows


def summarize(data):
    return {
        a: {
            f: dict(
                n=len(c),
                count=int(c.sum()),
                mean=float(v.mean()),
                median=float(np.median(v)),
                sd=float(v.std(ddof=1)),
            )
            for f, (c, v) in e.items()
        }
        for a, e in data.items()
    }


sample = [0, 30, 60, 270, 330]


def xray():
    detail, totals, local, by_seed = [], [], [], []
    with (
        np.load(R / "blind_structural.npz") as z,
        np.load(R / "blind_sensors.npz") as bit,
    ):
        for arm in [old[2], new[0]]:
            for body, (n, fs) in bodies.items():
                keys = [arm + "_" + f for f in fs]
                struct = np.stack([z[k] for k in keys])
                use = np.stack([z[k + "_use"] for k in keys])
                mw = np.stack([z[k + "_mw"] for k in keys])
                counts = np.stack([np.bitwise_count(bit[k]) for k in keys])
                assert np.array_equal(counts.sum(-1), struct[..., 0].sum(-1))
                x = struct.mean((0, 1)) / n
                for i, b in enumerate(x):
                    t = i * 30
                    count = b[:, 0].sum()
                    r = dict(
                        arm=arm,
                        body=body,
                        seconds=t,
                        seeds=32,
                        fields=len(fs),
                        channels=n,
                        M_active=count,
                        sparsity=1 - count / 36,
                        gate_sum=b[:, 1].sum(),
                        sprouts_30s=b[:, 3].sum(),
                        prunes_30s=b[:, 4].sum(),
                    )
                    totals.append(r)
                    if t not in sample:
                        continue
                    w = mw[:, :, sample.index(t)].reshape(-1, 36)
                    assert np.allclose(abs(w).mean(0), b[:, 2])
                    quantiles = np.quantile(w, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
                    for j, (p, m, weight, plus, minus, ever, k60, k270) in enumerate(b):
                        detail.append(
                            dict(
                                **r,
                                j=j,
                                feature=features[j],
                                frequency=p,
                                mean_gate=m,
                                mean_abs_mw=weight,
                                mean_mw=w[:, j].mean(),
                                rms_mw=np.sqrt(np.mean(w[:, j] ** 2)),
                                **dict(
                                    zip(
                                        ("p05", "p25", "p50", "p75", "p95"),
                                        quantiles[:, j],
                                    )
                                ),
                                ever_frequency=ever,
                                continuous_from_60=k60 if t >= 60 else "",
                                continuous_from_270=k270 if t >= 270 else "",
                                feature_sprouts=plus,
                                feature_prunes=minus,
                            )
                        )
                for h, f in enumerate(fs):
                    # Single-injury fields have a fixed disconnection set. A gain change has no disconnected channel.
                    mask = [10, 160, 0, 40, 32, 170, 10][fields.index(f)]
                    for seed in range(32):
                        gate, active = use[h, seed, 1:, :, :2].mean(axis=(0, 1)) / (
                            1500 * 36
                        )
                        by_seed.append(
                            dict(
                                arm=arm,
                                body=body,
                                field=f,
                                seed=8101 + seed,
                                mean_gate=gate,
                                active_fraction=active,
                                atp_equivalent=22.5 * (gate + active),
                                **{
                                    "active_" + str(t): counts[h, seed, t // 30].mean()
                                    for t in sample
                                },
                            )
                        )
                    if f in ("ABA", "gain03"):
                        continue
                    hit = (mask >> np.arange(n)) & 1
                    for damaged in (1, 0):
                        idx = hit == damaged
                        for i in range(12):
                            c = counts[h, :, i][:, idx]
                            m, a, on, off = use[h, :, i][:, idx].mean((0, 1))
                            local.append(
                                dict(
                                    arm=arm,
                                    body=body,
                                    field=f,
                                    seconds=i * 30,
                                    disconnected_group=damaged,
                                    channels=int(idx.sum()),
                                    M_active=c.mean(),
                                    sparsity=1 - c.mean() / 36,
                                    gate_sum_30s=m / 1500,
                                    active_30s=a / 1500,
                                    sprouts_30s=on,
                                    prunes_30s=off,
                                )
                            )
    return detail, totals, local, by_seed


def trajectory():
    """Descriptive rank changes within the actual draws. No additional selection."""
    from train import balanced

    result = []
    for rep in (0, 1):
        with np.load(R / f"training2_{rep}.npz") as archive:
            for i, (genes, center, measures, usage, score) in enumerate(
                zip(*[archive[k] for k in ("genes", "centers", "c", "usage", "scores")])
            ):
                raw = balanced(measures, 1)
                penalty = 45 * usage[:, :2].mean(1).reshape(32, 4).mean(1)
                assert np.array_equal(raw - penalty, score)
                best = int(score.argmax())
                free = int(raw.argmax())
                paid_rank = np.argsort(np.argsort(score, kind="stable"), kind="stable")
                base_rank = np.argsort(np.argsort(raw, kind="stable"), kind="stable")
                avg = usage.reshape(32, 4, 3).mean(1)
                passed = measures[:, 8].reshape(32, 4).sum(1)
                result.append(
                    dict(
                        rep=rep,
                        gen=i,
                        center_theta=0.05
                        * math.exp(5 * math.tanh(0.5 * float(center[63]))),
                        silent_draws=int(np.sum(avg[:, 1] == 0)),
                        passes=int(passed.sum()),
                        paid_winner=best,
                        paid_score=score[best],
                        paid_pass=int(passed[best]),
                        paid_cost=penalty[best],
                        raw_winner=free,
                        raw_score=raw[free],
                        raw_pass=int(passed[free]),
                        raw_cost=penalty[free],
                        winner_changed=int(best != free),
                        ranks_changed=int((paid_rank != base_rank).sum()),
                        max_raw_lost=raw[free] - raw[best],
                        mean_life_active=36 * avg[:, 1].mean(),
                    )
                )
    return result


def outputs():
    check("blind")
    d = load()
    t = tests(d)
    detail, totals, local, by_seed = xray()
    allrows = table("blind_per_seed.csv") + table("aba_per_seed.csv")
    health = {}
    for arm in arms:
        health[arm] = {}
        for f in fields:
            group = [r for r in allrows if r["arm"] == arm and r["field"] == f]
            health[arm][f] = dict(
                upright=sum(int(r["upright"]) for r in group),
                **{
                    k: np.mean([float(r[k]) for r in group])
                    for k in ["early", "storm"]
                    + (
                        ["repair1", "repair2"]
                        if f == "ABA"
                        else ["adapt", "live270", "repair"]
                    )
                },
            )
    results = dict(
        training_lives=51200,
        selection_lives=768,
        dev_lives=96,
        blind_lives=1120,
        historical_replays=672,
        net_bytes=264,
        lambda_atp=45.0,
        dev=summarize(load(True)),
        blind=summarize(d),
        health=health,
        holm_family=len(t),
        significant=sum(r["reject"] for r in t),
        structure=totals,
        threshold_270={
            r["body"]: bool(r["M_active"] <= 21)
            for r in totals
            if r["arm"] == new[0] and r["seconds"] == 270 and r["body"] != "ABA"
        },
    )
    return {
        "summary.json": dump(results),
        "rank_diagnostics.csv": csvtext(trajectory()),
        "paired_holm.csv": csvtext(t),
        "synapse_xray.csv": csvtext(detail),
        "joint_pruning.csv": csvtext(local),
        "usage_per_seed.csv": csvtext(by_seed),
    }


if __name__ == "__main__":
    for name, content in outputs().items():
        with (R / name).open("x") as out:
            out.write(content)
