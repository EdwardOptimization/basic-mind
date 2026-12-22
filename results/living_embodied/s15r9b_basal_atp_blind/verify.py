"""Run with python3 -B verify.py. Fresh native builds, replay and independent tests."""

import runtime
import os, sys, subprocess, csv, json, math, itertools
from collections import Counter
from fractions import Fraction
from pathlib import Path
import integrity as p
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def independent(delta):
    # Group equal magnitudes. Count positive subsets by binomial multiplicity.
    # Unlike inference.py, count both tails directly and use rational p values.
    by_size = Counter(abs(v) for v in delta if v)
    n = sum(by_size.values())
    ranks = {}
    dist = Counter({0: 1})
    offset = 0
    for size, k in sorted(by_size.items()):
        r = ranks[size] = 2 * offset + k + 1
        offset += k
        prev, dist = dist, Counter()
        for j in range(k + 1):
            for s, multiplicity in prev.items():
                dist[s + r * j] += multiplicity * math.comb(k, j)
    w = sum(ranks[v] for v in delta if v > 0)
    total = n * (n + 1)
    assert sum(dist.values()) == 2**n and max(dist) == total
    tail = sum(
        cnt for s, cnt in dist.items() if abs(2 * s - total) >= abs(2 * w - total)
    )
    return n, w / 2, (total - w) / 2, Fraction(tail, 2**n)


def review(rec, probe):
    with open("results/paired_seeds.csv") as f:
        seeds = {(x["group"], int(x["seed"])): x for x in csv.DictReader(f)}
    names = [
        "A",
        "B",
        "C",
        "A-NoPlastic",
        "B-NoPlastic",
        "A-5Hz",
        "B-5Hz",
        "C-5Hz",
        "C-5Hz-NoPlastic",
    ]
    assert len(seeds) == 288
    # Reconstruct individual metrics from FP64 records, independent of analysis.py.
    for i, name in enumerate(names):
        for j in range(32):
            x = seeds[name, j + 8101]
            r = rec[i, j]
            y = probe[i, j]
            metrics = dict(
                waypoint_pass=np.mean((y[:, 42] >= 40) & (y[:, 44] > 0)),
                waypoint_mm_s=np.mean(y[:, 95:97]),
                Hex12_pass=int(y[4, 42] >= 40 and y[4, 44] > 0),
                cos6=y[:, 3:42:7].mean(),
                ATP_active=(r[:, :, 21] + 40 * r[:, :, 22] + 12 * r[:, :, 24]).mean(),
                sum_p2=r[:, :, 8].mean(),
                sigma2=r[:, :, 7].mean(),
                remodel_late=r[:, 220:300, 22].mean(),
                wake_ratio=np.mean(r[:, 60:70, 7].sum(1) / r[:, 50:60, 7].sum(1)),
                blind_td_share=np.mean(r[:, :, 49].sum(1) / r[:, :, 20].sum(1)),
            )
            for k, v in metrics.items():
                assert math.isclose(v, float(x[k]), abs_tol=1.0e-12, rel_tol=1.0e-12), (
                    name,
                    j,
                    k,
                )
    with open("results/paired_holm.csv") as f:
        tab = list(csv.DictReader(f))
    assert len(tab) == 74
    assert Counter(x["block"] for x in tab) == {"50Hz": 45, "5Hz": 20, "cross": 9}
    assert [[x[k] for k in ("block", "metric", "left", "right")] for x in tab] == read(
        "raw/family.json"
    )
    probs = []
    for x in tab:
        assert all(x.values()) and int(x["n"]) == 32
        k = x["metric"]
        pairs = [
            tuple(float(seeds[x[side], s][k]) for side in ("left", "right"))
            for s in range(8101, 8133)
        ]
        delta = [
            (round(5 * l) - round(5 * r)) / 5 if k == "waypoint_pass" else l - r
            for l, r in pairs
        ]
        n, w, v, prob = independent(delta)
        assert (n, w, v, float(prob)) == tuple(
            float(x[h]) for h in ("nonzero", "Wplus", "Wminus", "p_exact")
        )
        assert math.isclose(
            math.fsum(delta) / 32, float(x["mean_delta"]), abs_tol=1e-13
        )
        probs.append(prob)
    for x, q in zip(tab, probs):
        # For a tie the first occurrence gives the largest multiplier.
        corrected = min(
            1, max(z * sum(t >= z for t in probs) for z in set(probs) if z <= q)
        )
        assert float(corrected) == float(x["p_holm"]) and int(x["reject"]) == int(
            corrected <= Fraction(1, 20)
        )
    print("Independent review passed for all 288 seed rows and 74 tests.", flush=True)


def main():
    os.chdir(p.root)
    assert __debug__
    if sys.prefix != str(p.venv.parents[1].resolve()):
        os.execv(p.venv, [str(p.venv), "-B", "verify.py"])
    import stages, exam_fixed, analysis

    p.check(
        "checksums", "sources", "frozen", "champion", "stage2", "correction", "measured"
    )
    assert Path("exam_fixed.py").read_bytes() == Path("exam.py").read_bytes().replace(
        b"59:,23", b"60:,23", 1
    )
    assert (
        read("raw/lock.json")["utc"]
        < read("raw/champion.json")["start"]
        < read("raw/champion.json")["finish"]
        < read("raw/stage2.json")["start"]
        < read("results/audit.json")["start"]
    )
    assert (
        p.hashfile(p.root.parent / "s15r8_purehebb_nobetafloor/raw/hex12.xml")
        == p.hashfile("raw/hex12.xml")
        == read("raw/stage2.json")["sha256"]
    )
    stages.originals()
    p.genes()
    subprocess.run([str(p.venv), "-B", "stages.py", "recheck"], check=True)
    result = exam_fixed.evaluate(True)
    rec, y = result["records"], result["probe"]
    for path in analysis.save(rec, y, Path("tmp")):
        assert path.read_bytes() == (Path("results") / path.name).read_bytes(), path
    review(rec, y)
    p.check("checksums")
    print(
        "PASS | A B C | 1440 lives + 4320 clones | 5760 exact trace digests | 74 global Holm tests"
    )


if __name__ == "__main__":
    main()
