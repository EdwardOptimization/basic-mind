#!/usr/bin/env python3
"""Read-only verification of sealed artifacts. Scratch files stay under ./tmp."""

from pathlib import Path
import sys, tempfile, os

sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError("assertions required")
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, os.getcwd())
from run import R, preflight, suite, check, csvtext, dump, np, json, arms, fields, sha
from analysis import compute, loadrows
from scipy.stats import binomtest
from itertools import groupby


def inventory():
    check("frozen")
    check("checksums")
    expected = {
        str(Path(line.split(maxsplit=1)[1]))
        for line in Path("checksums.sha256").read_text().splitlines()
    }
    files = [p for p in Path(".").rglob("*") if p.is_file()]
    assert sum(p.stat().st_size for p in files) < 30000000
    assert expected == {
        str(p)
        for p in files
        if p.parts[0] not in ["tmp", "__pycache__"] and p.name != "checksums.sha256"
    }
    assert (
        sha("frozen.sha256")
        == "2ccfa9a5ba321f2512d726c8a63256c32ff11055097562a4411d06e6a32b3251"
    )


def exact(d, method):
    # Separate sign distribution via integer polynomial coefficients.
    x = [float(v) for v in d if v]
    n = len(x)
    if method == "McNemar":
        return binomtest(sum(t > 0 for t in x), n).pvalue if n else 1.0
    if method == "Wilcoxon":
        ranks = {}
        first = 1
        for z, grp in groupby(sorted(map(abs, x))):
            count = len(list(grp))
            ranks[z] = 2 * first + count - 1
            first += count
        w = [ranks[abs(v)] for v in x]
    else:
        assert method == "sign_flip"
        w = [abs(int(v)) for v in x]
    pos = sum(k for k, v in zip(w, x) if v > 0)
    cutoff = min(pos, sum(w) - pos)
    q = 1
    bits = n + 1
    for k in w:
        q += q << (bits * k)
    mask = (1 << bits) - 1
    total = 0
    for i in range(cutoff + 1):
        total += q & mask
        q >>= bits
    return min(1.0, 2 * total / 2**n)


def independent(rows, pairs, summary):
    table = {(r["arm"], r["seed"], r["field"]): r for r in rows}

    def extract(a, s, f):
        t = f.split("_")
        r = table[a, s, t[0]]
        p = "" if len(t) == 1 else t[1] + "_"
        v = r[p + "read"]
        good = min(r["live_low"], r[p + "probe_low"]) > 0 and v >= 40
        assert (
            good == r[p + "success"]
            and int(good and r[p + "captures"] >= 1) == r[p + "strict"]
        )
        return [int(good), int(good and r[p + "captures"] >= 1), v]

    core = {}
    for a in arms:
        x = np.array(
            [
                [extract(a, s, f) for f in fields[:6] + ["ABA_A1", "ABA_B", "ABA_A2"]]
                for s in range(8101, 8133)
            ]
        )
        core[a] = {
            f: x[:, i] for i, f in enumerate(fields[:6] + ["ABA_A1", "ABA_B", "ABA_A2"])
        }
        core[a]["ABA_all"] = x[:, 6:].min(1)
        core[a]["core4"] = x[:, :4].min(1)
        core[a]["core128"] = x[:, :4].reshape(128, 3)
        core[a]["core_seed"] = x[:, :4].sum(1) / [1, 1, 4]
        assert x[:, :4, 0].sum() == summary["blind"][a]["core"]["success"]["k"]
        assert x[:, :4, 1].sum() == summary["blind"][a]["core"]["strict"]["k"]
    ps = []
    assert len({(p["endpoint"], p["outcome"], p["control"]) for p in pairs}) == 156
    for p in pairs:
        e = p["endpoint"]
        j = ["success", "strict", "read"].index(p["outcome"])
        d = core[arms[0]][e][:, j] - core[p["control"]][e][:, j]
        method = (
            "Wilcoxon" if j == 2 else ("sign_flip" if e == "core_seed" else "McNemar")
        )
        assert method == p["test"] and d.mean() == p["delta"]
        prob = exact(d, method)
        np.testing.assert_allclose(prob, p["p"], rtol=1e-12, atol=0)
        ps.append(prob)
    order = np.argsort(ps)
    adjusted = np.minimum(
        1, np.maximum.accumulate(np.array(ps)[order] * np.arange(156, 0, -1))
    )
    np.testing.assert_allclose(
        [pairs[i]["holm"] for i in order], adjusted, rtol=1e-12, atol=0
    )

    def wins(e, a):
        return any(
            p["control"] == a
            and p["endpoint"] == e
            and p["outcome"] != "strict"
            and p["delta"] > 0
            and p["plus_stat"] > p["minus_stat"]
            and p["holm"] <= 0.05
            for p in pairs
        )

    b = core[arms[0]]
    ok = min(b["core128"][:, :2].sum(0)) >= 103 and b["Hex12"][:, 0].sum() >= 24
    for f in fields[0], fields[3]:
        s = [table[arms[0], n, f] for n in range(8101, 8133)]
        ok &= (
            sum(r["min_up60"] > 0 for r in s) >= 30
            and np.mean([r["storm"] for r in s]) >= 80
        )
    ok &= (
        all(wins("core_seed", a) for a in arms[1:])
        and all(wins(e, a) for e in ("rear160", "mask40") for a in arms[3:])
        and all(wins("Hex12", a) for a in arms[1:3])
    )
    assert bool(ok) == summary["scientific_pass"] and summary["exit_code"] == (
        0 if ok else 2
    )


def main():
    inventory()
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        m, pre = preflight(folder)
        assert dump(pre) == (R / "preflight.json").read_text()
        dev, dt, _ = suite(m, True)
        blind, bt, curves = suite(m, False)
        assert np.array_equal(curves, np.load(R / "curves.npy"))
        for name, rows in [
            ("dev", dev),
            ("blind", [r for r in blind if r["field"] != "ABA"]),
            ("aba", [r for r in blind if r["field"] == "ABA"]),
        ]:
            assert csvtext(rows) == (R / (name + "_per_seed.csv")).read_text(), name
        recorded = loadrows("timing")
        for r, t in zip(recorded, dt + bt, strict=True):
            assert (
                r["arm"] == t["arm"]
                and r["field"] == t["field"]
                and int(r["seed"]) == t["seed"]
                and int(r["active_ticks"]) == t["active_ticks"]
            )
            assert 0 < t["p99_ms"] < 0.2
        summary, pairs, audit = compute(dev, blind, recorded, pre)
        independent(blind, pairs, summary)
        assert dump(summary) == (R / "summary.json").read_text()
        assert dump(audit) == (R / "audit.json").read_text()
        assert csvtext(pairs) == (R / "paired_holm.csv").read_text()
        print(
            "Engineering PASS | validation 32 | E5.5 blocks 320 | dev 120 | blind 1120 | Holm 156"
        )
        print(
            "Replay max life p99 ms",
            max(r["p99_ms"] for r in dt + bt),
            "checks",
            audit["disconnected_checks"],
        )
        print("Scientific failures", [k for k, v in summary["gates"].items() if not v])
    inventory()
    return summary["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
