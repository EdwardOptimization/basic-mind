import env
from exam import R, arms, fields, csvtext, dump, check
import numpy as np
from scipy.stats import rankdata, binomtest
import csv, math
from pathlib import Path

pairs = [("C", "A"), ("C", "B"), ("B", "A"), ("C", "C-NoPlastic")]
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
    assert len(d) == len(rows) == len(seeds) * 4 * (6 if dev else 7)
    result = {}
    for a in arms:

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


def xray():
    rows = []
    totals = []
    with np.load(R / "blind_structural.npz") as z:
        for body, (n, fs) in bodies.items():
            x = np.stack([z[f] for f in fs]).mean((0, 1)) / n
            for t, b in enumerate(x):
                count = b[:, 0].sum()
                r = dict(
                    body=body,
                    seconds=t * 30,
                    n_seeds=32,
                    fields=len(fs),
                    channels=n,
                    M_active=count,
                    body_active=count * n,
                    sparsity=1 - count / 36,
                    gate_sum=b[:, 1].sum(),
                    sprouts_30s=b[:, 3].sum(),
                    prunes_30s=b[:, 4].sum(),
                )
                totals.append(r)
                for j, (p, m, w, plus, minus, ever, kept60, kept270) in enumerate(b):
                    rows.append(
                        dict(
                            **r,
                            j=j,
                            feature=features[j],
                            frequency=p,
                            ever_frequency=ever,
                            continuous_from_60=kept60 if t >= 2 else "",
                            continuous_from_270=kept270 if t >= 9 else "",
                            mean_gate=m,
                            mean_abs_mw=w,
                            feature_sprouts=plus,
                            feature_prunes=minus,
                        )
                    )
    return rows, totals


def sensors():
    rows = []
    for split, num, first, ns in [
        ("dev", 8, 8001, (8, 6)),
        ("blind", 32, 8101, (8, 6, 12)),
    ]:
        with np.load(R / f"{split}_sensors.npz") as z:
            for arm in "BC":
                for n in ns:
                    p = np.stack(
                        [z[f"{arm}_{n}_{s}"] for s in range(first, first + num)]
                    )
                    raw, norm = np.sqrt(p.mean(0))
                    for j, name in enumerate(features):
                        rows.append(
                            dict(
                                split=split,
                                arm=arm,
                                channels=n,
                                seeds=num,
                                j=j,
                                feature=name,
                                raw_rms=raw[j],
                                agc_rms=norm[j],
                                raw_relative=raw[j] / raw[:16].mean(),
                                agc_relative=norm[j] / norm[:16].mean(),
                            )
                        )
    return rows


def retention():
    rows = []
    with np.load(R / "blind_structural.npz") as z:
        for body, (n, fs) in bodies.items():
            pool = np.concatenate([z[f] for f in fs])
            assert pool.shape[0] == 32 * len(fs)
            for j, name in enumerate(features):
                x = pool[:, :, j]
                N = len(x) * n
                counts = x[:, :, 0]
                on = x[:, :, 3]
                off = x[:, :, 4]
                k = 11
                assert np.all(x[:, k, 5] <= on[:, : k + 1].sum(1))
                assert np.all(x[:, 9, 6] <= counts[:, 2])
                assert np.all(x[:, k, 7] <= counts[:, 9])
                rows.append(
                    dict(
                        body=body,
                        j=j,
                        feature=name,
                        lives=len(x),
                        slots=N,
                        lives_opened=int((x[:, k, 5] > 0).sum()),
                        slots_opened=int(x[:, k, 5].sum()),
                        sprouts=int(on[:, : k + 1].sum()),
                        prunes=int(off[:, : k + 1].sum()),
                        active_60=int(counts[:, 2].sum()),
                        active_270=int(counts[:, 9].sum()),
                        active_330=int(counts[:, k].sum()),
                        kept_60_270=int(x[:, 9, 6].sum()),
                        kept_270_330=int(x[:, k, 7].sum()),
                        ever_frequency=x[:, k, 5].sum() / N,
                        freq_270=counts[:, 9].sum() / N,
                        freq_330=counts[:, k].sum() / N,
                        mean_gate_270=x[:, 9, 1].sum() / N,
                        mean_abs_mw_270=x[:, 9, 2].sum() / N,
                    )
                )
    return rows


def outputs():
    check("blind")
    d = load()
    t = tests(d)
    rows, tot = xray()
    result = dict(
        training_lives=153600,
        selection_lives=2304,
        dev_lives=192,
        blind_lives=896,
        net_bytes=[240, 240, 264],
        dev=summarize(load(True)),
        blind=summarize(d),
        holm_family=len(t),
        significant=sum(r["reject"] for r in t),
        structure=tot,
    )
    return {
        "summary.json": dump(result),
        "agc_rms.csv": csvtext(sensors()),
        "retention_330.csv": csvtext(retention()),
        "paired_holm.csv": csvtext(t),
        "synapse_xray.csv": csvtext(rows),
    }


if __name__ == "__main__":
    for path, s in outputs().items():
        (R / path).write_text(s)
