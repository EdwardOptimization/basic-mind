"""Pre-registered endpoints. Rows paired by the integer world seed."""

from run import R, arms, fields, np, csv, Path, dump, csvtext, json, sha, P
from scipy.stats import rankdata
from functools import lru_cache
from math import comb, sqrt


def loadrows(name):
    return list(csv.DictReader((R / (name + ".csv")).open()))


@lru_cache(None)
def samples(n):
    return np.random.default_rng(151502).integers(n, size=(20000, n))


def ci(a):
    return np.quantile(a, [0.025, 0.975]).tolist()


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    u = k + z * z / 2
    v = z * sqrt(k * (n - k) / n + z * z / 4)
    return [max(0, (u - v) / (n + z * z)), min(1, (u + v) / (n + z * z))]


def estimate(x, binary=False):
    x = np.asarray(x).reshape(len(x), -1)
    avg = x.mean(1)
    info = dict(mean=float(x.mean()), cluster95=ci(avg[samples(len(x))].mean(1)))
    if binary:
        k = int(x.sum())
        info.update(k=k, n=x.size, wilson95=wilson(k, x.size))
    return info


def conditional(x, y):
    n = int(x.sum())
    k = int((x * y).sum())
    idx = samples(len(x))
    den = x[idx].sum(1)
    num = (x * y)[idx].sum(1)
    return dict(
        k=k,
        n=n,
        mean=k / n if n else None,
        wilson95=wilson(k, n),
        cluster95=ci(num[den > 0] / den[den > 0]) if n else None,
        valid_boot=int((den > 0).sum()),
    )


def signprob(weights, obs):
    # Twice the lower tail of the exact conditional sign distribution.
    weights = list(map(int, weights))
    target = min(int(obs), sum(weights) - int(obs))
    dp = [1] + [0] * target
    for w in weights:
        for j in range(target, w - 1, -1):
            dp[j] += dp[j - w]
    return min(1.0, 2 * sum(dp) / 2 ** len(weights))


def test(name, other, col, x, y, kind):
    d = x - y
    boot = estimate(d)["cluster95"]
    if name == "core128":
        boot = estimate(d.reshape(32, 4))["cluster95"]
    z = d[d != 0]
    plus = int((d > 0).sum())
    minus = int((d < 0).sum())
    if kind == "McNemar":
        w1, w2 = plus, minus
        p = min(
            1.0,
            2 * sum(comb(len(z), i) for i in range(min(plus, minus) + 1)) / 2 ** len(z),
        )
    else:
        weights = (
            (rankdata(abs(z)) * 2).astype(int)
            if kind == "Wilcoxon"
            else abs(z).astype(int)
        )
        unit = 2 if kind == "Wilcoxon" else 1
        w1 = weights[z > 0].sum() / unit
        w2 = weights[z < 0].sum() / unit
        p = signprob(weights, w1 * unit)
    return dict(
        endpoint=name,
        control=other,
        outcome=col,
        test=kind,
        n=len(d),
        positive=plus,
        negative=minus,
        zero=len(d) - plus - minus,
        plus_stat=w1,
        minus_stat=w2,
        delta=d.mean(),
        lo=boot[0],
        hi=boot[1],
        p=p,
    )


def unpack(rows, dev):
    seeds = list(range(8001, 8009) if dev else range(8101, 8133))
    data = {(r["field"], r["arm"], int(r["seed"])): r for r in rows}
    assert len(data) == len(rows) == (120 if dev else 1120)

    def get(f, a, key):
        return np.array([float(data[f, a, s][key]) for s in seeds])

    return get


def endpoints(get, a):
    out = {}
    cols = ["success", "strict", "read"]
    for f in fields[:6]:
        out[f] = {k: get(f, a, k) for k in cols}
    for t in ["A1", "B", "A2"]:
        out["ABA_" + t] = {k: get("ABA", a, t + "_" + k) for k in cols}
    for group, fs in [
        ("core4", fields[:4]),
        ("ABA_all", ["ABA_A1", "ABA_B", "ABA_A2"]),
    ]:
        out[group] = {}
        for k in cols:
            x = np.stack([out[f][k] for f in fs], axis=1)
            out[group][k] = x.min(1)
            if group == "core4":
                out.setdefault("core128", {})[k] = x.flatten()
                out.setdefault("core_seed", {})[k] = (
                    x.mean(1) if k == "read" else x.sum(1)
                )
    return out


def family(get):
    allrows = []
    full = endpoints(get, arms[0])
    for other in arms[1:]:
        cmp = endpoints(get, other)
        for name, metrics in full.items():
            for col, x in metrics.items():
                kind = (
                    "Wilcoxon"
                    if col == "read"
                    else ("sign_flip" if name == "core_seed" else "McNemar")
                )
                allrows.append(test(name, other, col, x, cmp[name][col], kind))
    assert len(allrows) == 156
    running = 0.0
    for i, r in enumerate(sorted(allrows, key=lambda t: t["p"])):
        running = min(1.0, max(running, (len(allrows) - i) * r["p"]))
        r.update(
            holm=running,
            win=int(
                running <= 0.05 and r["delta"] > 0 and r["plus_stat"] > r["minus_stat"]
            ),
        )
    return allrows


def describe(rows, dev):
    get = unpack(rows, dev)
    out = {}
    for a in arms[:3] if dev else arms:
        u = out[a] = {}
        for field in fields[: 5 if dev else 7]:
            binary = ["up60", "upright", "success", "strict"]
            continuous = ["early", "storm"]
            if field == "ABA":
                binary += ["both_success", "both_strict"] + [
                    l + "_" + c
                    for l in ["A1", "B", "A2"]
                    for c in ["success", "strict"]
                ]
                continuous += ["A1_read", "B_read", "A2_read", "repair1", "repair2"]
            else:
                continuous += ["adapt", "read", "repair", "live270", "captures"]
            q = u[field] = {
                k: estimate(get(field, a, k), k in binary) for k in binary + continuous
            }
            if field == "ABA":
                for k in ("success", "strict"):
                    q["retention_" + k] = conditional(
                        get(field, a, "A1_" + k), get(field, a, "A2_" + k)
                    )
                q["A2_minus_A1"] = estimate(
                    get(field, a, "A2_read") - get(field, a, "A1_read")
                )
        agg = u["core"] = {}
        for k in ["success", "strict", "upright", "read", "repair"]:
            x = np.stack([get(f, a, k) for f in fields[:4]], axis=1)
            agg[k] = estimate(x, k not in ("read", "repair"))
            if k in ("success", "strict"):
                agg["all4_" + k] = estimate(x.min(1), True)
    return out


def gates(blind, tests):
    b = blind[arms[0]]

    def win(name, arm):
        return bool(
            any(
                t["win"]
                for t in tests
                if t["endpoint"] == name
                and t["control"] == arm
                and t["outcome"] in ["success", "read"]
            )
        )

    g = {}
    for name, f in [("Quad8", "front10"), ("Crawler6", "mask40")]:
        g[name + "_up60"] = b[f]["up60"]["k"] >= 30
        g[name + "_storm"] = b[f]["storm"]["mean"] >= 80
    for c in ["success", "strict"]:
        g["core_" + c] = b["core"][c]["k"] >= 103
    for name, aa in [
        ("core_seed", arms[1:]),
        ("rear160", arms[3:]),
        ("mask40", arms[3:]),
        ("Hex12", arms[1:3]),
    ]:
        for a in aa:
            g[name + "_vs_" + a] = win(name, a)
    g["Hex12_count"] = b["Hex12"]["success"]["k"] >= 24
    return g


def compute(dev, blind, tm, pre):
    pairs = family(unpack(blind, False))
    summary = dict(
        stage="S1.5-B2-Exam",
        candidate="rep1_mean_142",
        dev=describe(dev, True),
        blind=describe(blind, False),
        family_size=len(pairs),
        bootstrap=dict(seed=151502, resamples=20000, unit="seed"),
    )
    g = gates(summary["blind"], pairs)
    summary.update(
        gates=g, scientific_pass=all(g.values()), exit_code=0 if all(g.values()) else 2
    )
    rows = dev + blind
    assert len(tm) == len(rows) == 1240
    assert {(int(t["seed"]), t["arm"], t["field"]) for t in tm} == {
        (int(t["seed"]), t["arm"], t["field"]) for t in rows
    }
    assert all(0 < float(t["p99_ms"]) < 0.2 for t in tm) and all(
        float(r["max_torque"]) == 0 for r in rows
    )
    audit = dict(
        **pre,
        engineering_pass=True,
        mujoco="4.2.0",
        physics_bits=64,
        zero_synapse_birth=True,
        frozen_sha256=sha("frozen.sha256"),
        npz_bytes=P.stat().st_size,
        payload_bytes=240,
        dev_lives=len(dev),
        blind_lives=len(blind),
        disconnected_checks=sum(int(r["checks"]) for r in rows),
        max_abs_disconnected_torque=0.0,
        controller_calls=sum(30000 if r["field"] == "ABA" else 18000 for r in rows),
        timing={},
    )
    for a in arms:
        t = [r for r in tm if r["arm"] == a]
        audit["timing"][a] = {
            k: max(float(r[k]) for r in t) for k in ["p99_ms", "active_p99_ms"]
        }
    return summary, pairs, audit


if __name__ == "__main__":
    result = compute(
        loadrows("dev_per_seed"),
        loadrows("blind_per_seed") + loadrows("aba_per_seed"),
        loadrows("timing"),
        json.loads((R / "preflight.json").read_text()),
    )
    summary, pairs, audit = result
    (R / "summary.json").write_text(dump(summary))
    (R / "paired_holm.csv").write_text(csvtext(pairs))
    (R / "audit.json").write_text(dump(audit))
    print(summary["gates"], audit["timing"])
