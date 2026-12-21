#!/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python
"""Read-only integrity and independent endpoint verification, plus native replay."""

import sys, os, csv, json, math, subprocess
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
sys.dont_write_bytecode = True
Path("tmp").mkdir(exist_ok=True)
os.environ.update(
    TMPDIR=str(Path("tmp").resolve()),
    OMP_NUM_THREADS="28",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    XDG_CACHE_HOME=str(Path("tmp").resolve()),
)
if sys.prefix != "/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics":
    os.execv(
        "/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python",
        [
            "/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python",
            "-B",
            str(Path("verify.py").resolve()),
        ],
    )
if not __debug__:
    raise RuntimeError("enable assertions")
import numpy as np
from collections import defaultdict
from fractions import Fraction

R = Path("results")


def rows(name):
    with (R / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def near(x, y):
    assert math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=1e-11), (x, y)


def independent_flip(d):
    # Subsets of absolute nonzero magnitudes. Remove ties before enumeration.
    v = [abs(x) for x in d if x]
    if not sum(d):
        return 1.0
    cutoff = (sum(v) - abs(sum(d))) // 2

    def polys(vals):
        x = np.array([0], np.int64)
        for a in vals:
            x = np.append(x, x + a)
        return np.sort(x)

    left = polys(v[::2])
    right = polys(v[1::2])
    return int(np.searchsorted(right, cutoff - left, side="right").sum()) / 2 ** (
        len(v) - 1
    )


def recompute():
    summary = json.loads((R / "summary.json").read_text())
    assert Path("LOCK.md").read_text().startswith(Path("LOCK.initial.md").read_text())
    dev = rows("dev")
    cal = []
    for k in range(4):
        votes = 0
        vals = []
        for t in ["rear", "crawler"]:
            for i in range(3001, 3009):
                data = [
                    r
                    for r in dev
                    if (r["test"], int(r["profile"]), int(r["seed"])) == (t, k, i)
                ]
                assert len(data) == 7
                p, z = data[-2:]
                votes += int(
                    min(float(v["low"]) for v in data[:-1]) > 0
                    and int(p["caps"]) >= 1
                    and float(p["sum_v"]) >= 60
                )
                vals.append((float(p["sum_v"]) - float(z["sum_v"])) / 1.5)
        cal.append((votes, sum(vals) / 16, -k))
        item = summary["profile"]["grid"][k]
        assert votes == item["success"]
        near(cal[-1][1], item["pz"])
    profile = -max(cal)[2]
    assert (
        profile
        == summary["profile"]["profile"]
        == json.loads((R / "choice.json").read_text())["profile"]
    )
    tests = ["rear", "crawler", "front", "gain"]
    arms = "F3-00 F3-10 F3-01 F3-11 F3-ShuffledJ E3 Explore-Frozen Frozen-Base".split()
    groups = defaultdict(dict)
    data = rows("exam")

    def key(r):
        return r["test"], r["arm"], int(r["seed"])

    timing = {key(r): r for r in rows("exam_timing")}
    lives = {key(r): r for r in rows("lives")}
    obs = {}
    probes = {}
    for r in data:
        t, a, s = key(r)
        i = int(r["start"])
        b = r["branch"]
        n = 6 if t == "crawler" else 8
        mask = [160, 40, 10, 0][tests.index(t)] if 60 <= i < 300 else 0
        assert (
            int(r["profile"]) == profile
            and int(r["mask"]) == mask
            and int(r["gain"]) == int(t == "gain" and 60 <= i < 300)
        )
        assert (
            int(r["checks"]) == 6000 * mask.bit_count()
            and float(r["silent"]) == float(r["torque"]) == 0
        )
        assert 0 <= float(r["energy_error"]) < 2e-6 and int(r["slots"]) <= 4
        if b != "L" or a in arms[6:]:
            assert int(r["writes"]) == int(r["changes"]) == 0
        else:
            assert int(r["writes"]) == int(r["active"])
        m = [float(r["m" + str(j)]) for j in range(n)]
        for q, flag in [("dead", 1), ("live", 0)]:
            entries = [v for j, v in enumerate(m) if (mask >> j) & 1 == flag]
            near(sum(entries), r[q])
            assert int(r["n" + q[0]]) == len(entries) * int(r["active"]) * (b == "L")
        if (i, b) in groups[key(r)]:
            raise AssertionError("duplicate")
        groups[key(r)][i, b] = r
    assert len(groups) == len(timing) == len(lives) == 1024 and len(data) == 15360
    for k, g in groups.items():
        t, a, s = k
        assert 7101 <= s <= 7132 and a in arms
        seq = [g[i, "L"] for i in range(0, 330, 30)]
        assert sum(int(r["active"]) for r in seq[2:-1]) == int(timing[k]["n"])
        assert sum(int(r["active"]) for r in seq) == int(timing[k]["n_full"])
        up = all(float(r["low"]) > 0 for r in seq)
        end = float(seq[-1]["end_up"]) > 0
        flags = []
        steps = [30, 60, 90, 150, 210] if t == "rear" else [210]
        assert len(g) == 11 + 2 * len(steps)
        for time in steps:
            p, z = [g[time + 60, b] for b in "PZ"]
            if a in arms[6:]:
                assert p["action_hash"] == z["action_hash"]

            def hit(r):
                return int(
                    up
                    and float(r["low"]) > 0
                    and int(r["caps"])
                    and float(r["sum_v"]) >= 60
                )

            flags.append(hit(p))
            P, Z = [float(r["sum_v"]) / 1.5 for r in (p, z)]
            probes[k, time] = dict(P=P, Z=Z, PZ=P - Z, ok=hit(p), z_ok=hit(z))
        T = min(
            [steps[i] for i in range(len(flags) - 1) if flags[i] + flags[i + 1] == 2]
            + [240]
        )
        obs[k] = dict(
            **probes[k, 210], up=int(up), end=int(end), repair=int(seq[-1]["last_ms"])
        )
        if t == "rear":
            obs[k].update(T=T, stable=int(T < 240))
        for q, v in obs[k].items():
            near(v, lives[k][q])
    for v in summary["curve"]:
        pr = [
            r
            for ((t, a, s), u), r in probes.items()
            if (t, a, u) == ("rear", v["arm"], v["sec"])
        ]
        assert len(pr) == 32 and sum(x["ok"] for x in pr) == v["success"]
        for q in ("P", "Z", "PZ"):
            near(sum(r[q] for r in pr) / 32, v[q])
    for name in ("diagnostics", "groups", "repair", "curve", "safety", "contrasts"):
        table = rows(name)
        assert len(table) == len(summary[name])
        for raw, rec in zip(table, summary[name]):
            for k, v in rec.items():
                if isinstance(v, str) or v is None:
                    assert raw[k] == (v or "")
                else:
                    near(raw[k], v)
    assert len(probes) == 2048
    for r in rows("probes"):
        for q, x in probes[key(r), int(r["sec"])].items():
            near(r[q], x)
    for r in summary["groups"]:
        g = [
            v
            for (t, a, s), v in obs.items()
            if a == r["arm"] and r["test"] in ("all", t)
        ]
        assert (
            len(g) == r["n"]
            and sum(x["ok"] for x in g) == r["success"]
            and sum(x["z_ok"] for x in g) == r["Z_success"]
        )
        for q in ("P", "Z", "PZ"):
            near(sum(v[q] for v in g) / len(g), r[q])
        if r["test"] == "rear":
            near(sum(v["T"] for v in g) / 32, r["T"])
            assert sum(v["stable"] for v in g) == r["stable"]
    for r in summary["repair"]:
        lat = [
            v["repair"]
            for (t, a, s), v in obs.items()
            if (a, t) == (r["arm"], r["test"]) and v.get(r["condition"], 1)
        ]
        assert (len(lat), sum(i > 200 for i in lat), max(lat, default=None)) == (
            r["n"],
            r["late"],
            r["max_ms"],
        )
    for r in summary["diagnostics"]:
        g = [
            x
            for x in data
            if x["arm"] == r["arm"]
            and r["test"] in ("all", x["test"])
            and x["branch"] == "L"
            and 300 - r["window"] <= int(x["start"]) < 300
        ]

        def total(q):
            return math.fsum(float(x[q]) for x in g)

        for q in ("dead", "live"):
            count = total("n" + q[0])
            if count:
                near(total(q) / count, r[q])
        if r["dead"]:
            near(r["dead"] / r["live"], r["ratio"])
        for q in ("raw", "eff", "scaled"):
            near(math.sqrt(total(q + "_sq") / total("active")), r[q])
    for r in summary["safety"]:
        g = [x for x in data if x["arm"] == r["arm"]]
        for i, q in [("0", "healthy"), ("30", "storm")]:
            for field in ["active", "writes", "diff"]:
                assert (
                    sum(int(x[field]) for x in g if x["start"] == i)
                    == r[q + "_" + field]
                )
        for q in ["p99", "p99_full"]:
            near(max(float(x[q]) for k, x in timing.items() if k[1] == r["arm"]), r[q])
        assert sum(int(v["checks"]) for v in g) == r["checks"]
        for q in ["energy_error", "torque", "silent"]:
            near(max(float(x[q]) for x in g), r[q])
    # Rebuild contrasts using nested differences, without the analysis design matrix.
    tests_done = {}
    ps = []
    for r in summary["contrasts"]:
        kind, scope, q, h = [r[j] for j in ("method", "scope", "metric", "effect")]
        ts = tests if scope == "all" else [scope]
        d = []
        for s in range(7101, 7133):

            def score(a):
                def value(y):
                    if q == "PZ":
                        return round(1e6 * y["P"]) - round(1e6 * y["Z"])
                    return round(1e6 * y["P"]) if q == "P" else y[q]

                return sum(value(obs[t, a, s]) for t in ts)

            a, b, c, e, f = map(score, arms[:5])
            vals = {
                "J": (b - a) + (e - c),
                "V": (c - a) + (e - b),
                "JxV": (e - c) - (b - a),
                "10-shuf": b - f,
                "10-00": b - a,
                "01-00": c - a,
                "11-00": e - a,
                "11-10": e - b,
                "11-01": e - c,
            }
            d.append(vals[h])
        denom = (
            len(ts)
            * (1_000_000 if q in ("P", "PZ") else 1)
            * (2 if h in ("J", "V") else 1)
        )
        near(sum(d) / (32 * denom), r["estimate"])
        assert (sum(x > 0 for x in d), sum(x < 0 for x in d)) == (
            r["wins"],
            r["losses"],
        )
        if kind == "flip":
            p = independent_flip(d)
        else:
            assert kind == "McNemar"
            n = 32 - d.count(0)
            p = float(
                Fraction(
                    sum(
                        math.comb(n, j)
                        for j in range(n + 1)
                        if abs(2 * j - n) >= abs(sum(d))
                    ),
                    2**n,
                )
            )
        assert p == r["p"]
        ps.append(p)
        tests_done[kind, scope, q, h] = d, denom
    assert (
        len(tests_done) == len(ps) == 100
        and sum(k[0] == "flip" for k in tests_done) == 70
    )
    for r in summary["contrasts"]:
        adj = min(1, max(x * sum(y >= x for y in ps) for x in ps if x <= r["p"]))
        assert adj == r["holm"]
    for r in rows("seed_contrasts"):
        v, denom = tests_done["flip", r["scope"], r["metric"], r["effect"]]
        assert v[int(r["seed"]) - 7101] == int(r["numerator"]) and denom == int(
            r["denominator"]
        )
    flags = {
        x["arm"]: {
            "storm_clear": x["storm_active"] == 0,
            "gain_all_within_200ms": all(
                v["late"] == 0
                for v in summary["repair"]
                if v["test"] == "gain" and v["arm"] == x["arm"]
            ),
            "latency_ok": max(x["p99"], x["p99_full"]) < 0.2,
        }
        for x in summary["safety"]
    }
    return dict(
        lives=len(obs),
        blocks=len(data),
        probe_pairs=len(probes),
        flip=70,
        McNemar=30,
        holm_significant=sum(x["holm"] <= 0.05 for x in summary["contrasts"]),
        max_p99_ms=max(float(x["p99"]) for x in timing.values()),
        max_full_p99_ms=max(float(x["p99_full"]) for x in timing.values()),
        checks=sum(int(r["checks"]) for r in data),
        torque=0.0,
        silent=0.0,
        max_energy_error=max(float(x["energy_error"]) for x in data),
        healthy_active=sum(int(r["active"]) for r in data if r["start"] == "0"),
        storm_events=[
            (r["test"] + " " + r["seed"] + " " + r["arm"] + " " + r["active"])
            for r in data
            if r["start"] == "30" and int(r["active"])
        ],
        arm_gates=flags,
    )


def verify():
    for name in ["checksums", "inputs", "initial", "code", "frozen", "raw"]:
        subprocess.run(["sha256sum", "--quiet", "-c", name + ".sha256"], check=True)
    assert (
        sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file()) < 80_000_000
    )
    audit = json.loads((R / "audit.json").read_text())
    assert recompute() == audit["independent"]
    from replay import replay

    replay()
    print(
        "PASS integrity, independent endpoints and 100 tests, native full replay + upstream action equality. Scientific safety failures retained."
    )


if __name__ == "__main__":
    verify()
