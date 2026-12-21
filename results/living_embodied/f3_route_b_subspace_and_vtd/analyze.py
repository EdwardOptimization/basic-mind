from run import arms, tests, check
from pathlib import Path
import math, json, csv, numpy as np
from collections import defaultdict
from statistics import mean, median

R = Path("results")
seeds = range(7101, 7133)


def read(name):
    with (R / (name + ".csv")).open() as f:
        for r in csv.DictReader(f):
            yield {
                k: v
                if k in ("test", "arm", "branch")
                else int(v)
                if v.isdigit()
                else float(v)
                for k, v in r.items()
            }


def save(name, rows):
    with (R / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def jsonsave(name, d):
    (R / (name + ".json")).write_text(
        json.dumps(d, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )


def flip(d):
    # Count both closed tails of the 2^32 signed sums by a balanced split.
    def halves(v):
        z = np.array([0], dtype=np.int64)
        for x in v:
            z = np.concatenate((z + x, z - x))
        return z

    threshold = abs(sum(d))
    if not threshold:
        return 1.0
    a, b = halves(d[:16]), halves(d[16:])
    return (
        int(np.searchsorted(np.sort(b), -threshold - a, side="right").sum()) * 2 / 2**32
    )


def mcn(b, c):
    return min(
        1.0, 2 * sum(math.comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c)
    )


def infer(idx):
    out = []
    vectors = []
    signs = {"J": [-1, 1, -1, 1, 0], "V": [-1, -1, 1, 1, 0], "JxV": [1, -1, -1, 1, 0]}
    pairs = {"10-shuf": (1, 4), "10-00": (1, 0), "01-00": (2, 0), "11-00": (3, 0)}
    for name, (a, b) in pairs.items():
        signs[name] = [int(j == a) - int(j == b) for j in range(5)]
    for scope in ["all", "rear", "crawler"]:
        ts = tests if scope == "all" else [scope]
        for metric in ["ok", "PZ", "P"] + (["T"] if scope == "rear" else []):

            def integer(r):
                if metric in ["PZ", "P"]:
                    return round(r["P"] * 1e6) - (
                        round(r["Z"] * 1e6) if metric == "PZ" else 0
                    )
                return r[metric]

            for name, weights in signs.items():
                unit = (
                    len(ts)
                    * (2 if name in ("J", "V") else 1)
                    * (10**6 if metric in ["PZ", "P"] else 1)
                )
                d = [
                    sum(
                        c * integer(idx[t, arm, s])
                        for c, arm in zip(weights, arms)
                        for t in ts
                    )
                    for s in seeds
                ]
                out.append(
                    dict(
                        method="flip",
                        scope=scope,
                        metric=metric,
                        effect=name,
                        estimate=mean(d) / unit,
                        wins=sum(x > 0 for x in d),
                        losses=sum(x < 0 for x in d),
                        p=flip(d),
                    )
                )
                vectors.extend(
                    dict(
                        scope=scope,
                        metric=metric,
                        effect=name,
                        seed=s,
                        numerator=x,
                        denominator=unit,
                    )
                    for s, x in zip(seeds, d)
                )
    for scope in tests:
        for metric in ["ok"] + (["stable"] if scope == "rear" else []):
            for name, (a, b) in {**pairs, "11-10": (3, 1), "11-01": (3, 2)}.items():
                d = [
                    idx[scope, arms[a], s][metric] - idx[scope, arms[b], s][metric]
                    for s in seeds
                ]
                u, v = d.count(1), d.count(-1)
                out.append(
                    dict(
                        method="McNemar",
                        scope=scope,
                        metric=metric,
                        effect=name,
                        estimate=mean(d),
                        wins=u,
                        losses=v,
                        p=mcn(u, v),
                    )
                )
    assert len(out) == 100
    last = 0
    for k, r in enumerate(sorted(out, key=lambda x: x["p"])):
        last = r["holm"] = min(1.0, max(last, (100 - k) * r["p"]))
    save("contrasts", out)
    save("seed_contrasts", vectors)
    return out


def analyze():
    for f in ["raw", "code", "inputs", "frozen", "initial"]:
        check(f)
    blocks = list(read("exam"))
    timing = list(read("exam_timing"))
    key = lambda r: (r["test"], r["arm"], r["seed"])
    grouped = defaultdict(list)
    for r in blocks:
        grouped[key(r)].append(r)
    times = {key(r): r for r in timing}
    assert len(timing) == len(times) == len(grouped) == 1024
    idx = {}
    curves = []
    for t in tests:
        for a in arms:
            for s in seeds:
                k = t, a, s
                rows = grouped[k]
                tm = times[k]
                live = {r["start"]: r for r in rows if r["branch"] == "L"}
                assert list(live) == list(range(0, 330, 30))
                up = int(min(r["low"] for r in live.values()) > 0)
                probes = {
                    (r["start"] - 60, r["branch"]): r
                    for r in rows
                    if r["branch"] != "L"
                }
                base = dict(test=t, arm=a, seed=s)
                ok = []
                for sec in [30, 60, 90, 150, 210] if t == "rear" else [210]:
                    p, z = [probes[sec, b] for b in "PZ"]
                    speed, zero = p["sum_v"] / 1.5, z["sum_v"] / 1.5

                    def hit(r):
                        return int(
                            up
                            and r["low"] > 0
                            and r["caps"] > 0
                            and r["sum_v"] / 1.5 >= 40
                        )

                    flags = dict(
                        P=speed,
                        Z=zero,
                        PZ=speed - zero,
                        ok=hit(p),
                        z_ok=hit(z),
                        caps=p["caps"],
                    )
                    ok.append(flags["ok"])
                    curves.append(dict(**base, sec=sec, **flags))
                T = (
                    next(
                        (
                            u
                            for u, x, y in zip([30, 60, 90, 150], ok, ok[1:])
                            if x and y
                        ),
                        240,
                    )
                    if t == "rear"
                    else None
                )
                idx[k] = dict(
                    **base,
                    **flags,
                    T=T,
                    stable=int(T <= 150) if T else None,
                    up=up,
                    end=int(live[300]["end_up"] > 0),
                    repair=live[300]["last_ms"],
                    active=tm["n"],
                    p99=tm["p99"],
                    p99_full=tm["p99_full"],
                    healthy=live[0]["active"],
                    storm=live[30]["active"],
                    prefix=int(min(live[0]["low"], live[30]["low"]) > 0),
                )
    save("lives", list(idx.values()))
    save("probes", curves)
    contrasts = infer(idx)
    groups = []
    trend = []
    diagnostics = []
    safety = []
    repair = []
    for a in arms:
        for t in ["all"] + tests:
            sub = [r for r in idx.values() if r["arm"] == a and t in ("all", r["test"])]

            def total(q):
                return sum(r[q] for r in sub)

            groups.append(
                dict(
                    arm=a,
                    test=t,
                    n=len(sub),
                    success=total("ok"),
                    fail=len(sub) - total("ok"),
                    Z_success=total("z_ok"),
                    upright=total("up"),
                    P=total("P") / len(sub),
                    Z=total("Z") / len(sub),
                    PZ=total("PZ") / len(sub),
                    T=total("T") / 32 if t == "rear" else None,
                    stable=total("stable") if t == "rear" else None,
                )
            )
            if t != "all":
                for condition in ["up", "end", "all"]:
                    lat = [
                        r["repair"] for r in sub if condition == "all" or r[condition]
                    ]
                    repair.append(
                        dict(
                            arm=a,
                            test=t,
                            condition=condition,
                            n=len(lat),
                            late=sum(x > 200 for x in lat),
                            max_ms=max(lat, default=None),
                        )
                    )
            if t == "rear":
                for sec in [30, 60, 90, 150, 210]:
                    pr = [
                        r
                        for r in curves
                        if r["arm"] == a and r["test"] == t and r["sec"] == sec
                    ]
                    trend.append(
                        dict(
                            arm=a,
                            sec=sec,
                            success=sum(r["ok"] for r in pr),
                            **{q: mean(r[q] for r in pr) for q in ["P", "Z", "PZ"]},
                        )
                    )
            if a in arms[1:5]:
                for start in [60, 240]:
                    d = [
                        r
                        for r in blocks
                        if r["arm"] == a
                        and t in ("all", r["test"])
                        and r["branch"] == "L"
                        and start <= r["start"] < 300
                    ]

                    def acc(q):
                        return sum(r[q] for r in d)

                    dead = acc("dead") / acc("nd") if acc("nd") else None
                    live = acc("live") / acc("nl") if acc("nl") else None
                    diagnostics.append(
                        dict(
                            arm=a,
                            test=t,
                            window=300 - start,
                            dead=dead,
                            live=live,
                            ratio=dead / live if dead else None,
                            active=acc("active"),
                            fits=acc("fits"),
                            joint_sq=acc("joint_sq"),
                            **{
                                q: math.sqrt(acc(q + "_sq") / acc("active"))
                                if acc("active")
                                else None
                                for q in ("raw", "scaled", "eff")
                            },
                        )
                    )
        data = [r for r in blocks if r["arm"] == a]
        tim = [r for r in timing if r["arm"] == a]
        safe = dict(arm=a)
        for sec, tag in [(0, "healthy"), (30, "storm")]:
            h = [r for r in data if r["start"] == sec]
            for q in ["active", "writes", "diff"]:
                safe[tag + "_" + q] = sum(r[q] for r in h)
            safe[tag + "_lives"] = sum(r["active"] > 0 for r in h)
        safe.update(
            checks=sum(r["checks"] for r in data),
            **{
                q: max(r[q] for r in data) for q in ["torque", "silent", "energy_error"]
            },
            p99=max(r["p99"] for r in tim),
            p99_full=max(r["p99_full"] for r in tim),
            inactive=sum(r["n"] == 0 for r in tim),
        )
        safety.append(safe)
    for name, rows in [
        ("groups", groups),
        ("curve", trend),
        ("diagnostics", diagnostics),
        ("repair", repair),
        ("safety", safety),
    ]:
        save(name, rows)
    summary = dict(
        profile=json.loads((R / "choice.json").read_text()),
        groups=groups,
        curve=trend,
        diagnostics=diagnostics,
        contrasts=contrasts,
        repair=repair,
        safety=safety,
    )
    jsonsave("summary", summary)
    print("smallest p", sorted(contrasts, key=lambda x: x["p"])[:3])


if __name__ == "__main__":
    analyze()
