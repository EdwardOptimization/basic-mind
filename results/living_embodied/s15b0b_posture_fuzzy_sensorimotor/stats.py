from engine import fields, arms, np, R
import csv, json
from collections import Counter


def group(f):
    indices = np.arange(6 if f in [3, 4, 6] else 8)
    return (
        indices % 2 == 1
        if f == 2
        else (([10, 160, 0, 40, 32, 0, 0][f] >> indices) & 1).astype(bool)
    )


def metrics(z):
    records = []
    for (f, s, a, _), x, d, ms in zip(z["tasks"], z["rows"], z["digest"], z["p99"]):
        win = x if a < 0 else x[270:300]
        fallen = np.flatnonzero(x[:, 2] <= 0)
        t = int(fallen[0]) if len(fallen) else None
        v = float(win[:, 0].mean() * 20)
        cap = int(win[:, 1].sum())
        ok = t is None and v >= 40
        count = win[:, 36:44].sum(0)
        rate = 1000 * win[:, 28:36].sum(0) / np.maximum(count, 1)
        bad = group(f)
        g = win[:, 20 : 20 + len(bad)].mean(0)
        r = dict(
            field=fields[f],
            seed=int(s),
            arm="oracle" if a < 0 else arms[a],
            ok=int(ok),
            with_capture=int(ok and cap > 0),
            upright=int(t is None),
            speed_ok=int(v >= 40),
            progress=v,
            captures=cap,
            actual_xy=float(1000 * win[:, 8].mean()),
            lowest_up=float(x[:, 2].min()),
            substep_min=float(x[:, 3].min()),
            first_fall_sec=t,
            beta=float(win[:, 12:20].mean()),
            bad_good=float(g[bad].mean() / g[~bad].mean()) if bad.any() else None,
            covered=int((count >= 50).sum()),
            responsive=int(((count >= 50) & (rate >= 40)).sum()),
            checks=int(x[:, 4].sum()),
            torque=float(x[:, 10].max()),
            p99_ms=float(ms),
            sha256=d.tobytes().hex(),
        )
        for i in range(8):
            r[f"ticks_{i}"] = int(count[i])
            r[f"v_{i}"] = float(rate[i]) if count[i] else None
        if a >= 0:
            r.update(
                healthy=float(x[10:30, 0].sum()),
                storm=float(x[30:60, 0].mean() * 20),
                adaptation=float(x[60:270, 0].mean() * 20),
                repair=float(x[300:, 0].mean() * 20),
                upright60=int(x[:60, 2].min() > 0),
                upright270=int(x[:270, 2].min() > 0),
                upright300=int(x[:300, 2].min() > 0),
                read_only_ok=int(v >= 40 and win[:, 2].min() > 0),
                w2=float(win[:, 44].mean()),
                bal2=float(win[:, 46].mean()),
            )
        records.append(r)
    return records


def paired(life):
    out = []
    for i in range(40):
        a = life[i]
        for j in (1, 2, 3):
            b = life[i + 40 * j]
            assert (a["field"], a["seed"]) == (b["field"], b["seed"])
            out.append(
                dict(
                    field=a["field"],
                    seed=a["seed"],
                    ablation=b["arm"],
                    full=a["ok"],
                    ablated=b["ok"],
                    delta=a["ok"] - b["ok"],
                    capture_delta=a["with_capture"] - b["with_capture"],
                    progress_delta=a["progress"] - b["progress"],
                    upright_delta=a["upright"] - b["upright"],
                    actual_xy_delta=a["actual_xy"] - b["actual_xy"],
                )
            )
    return out


def agg(rows):
    keys = [
        "ok",
        "with_capture",
        "upright",
        "speed_ok",
        "captures",
        "checks",
        "upright60",
        "upright270",
        "upright300",
        "read_only_ok",
    ]
    d = {"n": len(rows)}
    for k in keys:
        if k in rows[0]:
            d[k] = sum(r[k] for r in rows)
    for k in [
        "progress",
        "actual_xy",
        "beta",
        "bad_good",
        "covered",
        "responsive",
        "healthy",
        "storm",
        "adaptation",
        "repair",
        "w2",
        "bal2",
    ]:
        if rows[0].get(k) != None:
            d[k] = float(np.mean([r[k] for r in rows]))
    return d


def paired_agg(p):
    return dict(
        wins=sum(r["delta"] == 1 for r in p),
        losses=sum(r["delta"] == -1 for r in p),
        both=sum(r["full"] * r["ablated"] for r in p),
        neither=sum((1 - r["full"]) * (1 - r["ablated"]) for r in p),
        net=sum(r["delta"] for r in p),
        speed_delta=float(np.mean([r["progress_delta"] for r in p])),
    )


def summary(o, l, p):
    oracle = {r["field"]: agg(o[i : i + 8]) for i, r in enumerate(o) if i % 8 == 0}
    oracle["core"] = agg(o[:32])
    part1 = {}
    delta = {}
    for j, a in enumerate(arms):
        ar = l[40 * j : 40 * j + 40]
        part1[a] = {f: agg(ar[i * 8 : i * 8 + 8]) for i, f in enumerate(fields[:5])}
        part1[a]["core"] = agg(ar[:32])
        if j:
            delta[a] = {
                f: paired_agg(
                    [
                        r
                        for r in p
                        if r["ablation"] == a
                        and (
                            r["field"] == f or (f == "core" and r["field"] != "mask32")
                        )
                    ]
                )
                for f in fields[:5] + ["core"]
            }
    full = part1[arms[0]]
    gates = dict(
        oracle_core=oracle["core"]["ok"] >= 26,
        oracle_health=min(oracle[f]["upright"] for f in fields[5:]) >= 7,
        infant_upright=min(full[f]["upright60"] for f in ["front10", "mask40"]) >= 7,
        infant_health=min(full[f]["healthy"] for f in ["front10", "mask40"]) >= 80,
        infant_core=full["core"]["ok"] >= 24,
        plastic_delta=delta[arms[3]]["core"]["net"] >= 4,
    )
    return dict(
        units="mm/s, ms",
        oracle=oracle,
        infants=part1,
        full_minus=delta,
        gates=gates,
        scientific_pass=all(gates.values()),
        isolated_EI_effect=None,
    )


def dump(name, x):
    (R / name).write_text(
        json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def make():
    o, l = [metrics(np.load(R / (f + "_raw.npz"))) for f in ["oracle", "life"]]
    p = paired(l)
    for name, rows in [("oracle", o), ("per_seed", l), ("paired", p)]:
        with (R / (name + ".csv")).open("w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    s = summary(o, l, p)
    dump("summary.json", s)
    for k, b in s["oracle"].items():
        print(k, b)
    for k, b in s["infants"].items():
        print(k, b["core"], s["full_minus"].get(k, {}).get("core"))
    print(s["gates"])


if __name__ == "__main__":
    make()
