#!/usr/bin/env python3
"""Independent replay, numerical and integrity checks. No new physical trials."""

import sys, os, ctypes as ct, csv, json, subprocess, hashlib
from pathlib import Path

base = Path(__file__).resolve().parent
os.chdir(base)
sys.dont_write_bytecode = True
sys.path.insert(0, str(base))
os.environ["TMPDIR"] = str(base / ".work")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "24")
import numpy as np
import run

R = base / "results"


def exact(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def rngs():
    g = np.empty((16, 2048, 2))
    w = np.zeros((16, 16500, 41))
    for i in range(16):
        seed = 8001 + i % 8
        d = (38, 32)[i // 8]
        rng = np.random.default_rng(seed + 20000)
        w[i, :, :d] = rng.standard_normal((16500, d)) * 0.0005
        w[i, :, d : d + 3] = rng.standard_normal((16500, 3)) * 0.2
        w[i, 1500:3000, :] *= 10
        a, r = (
            np.random.default_rng(seed)
            .uniform([-np.pi, 0.6], [np.pi, 1.0], (2048, 2))
            .T
        )
        g[i] = np.stack((np.cos(a), np.sin(a)), axis=1) * r[:, None]
    orig = run.streams()
    exact(w, orig[0])
    exact(g, orig[1])
    return w, g, orig[2]


def permutation(lib, weights):
    rng = np.random.default_rng(155048)
    lib.perm_test.restype = None
    timer = ct.CDLL(str(base / ".work/bench.so"))
    timer.bench.restype = ct.c_double
    errs = []
    times = []

    def call(x, p, w, arm):
        a = np.empty_like(p)
        lib.perm_test(n, len(x), arm, *run.ptr(x, p, w, a))
        assert np.isfinite(a).all()
        return a

    for j in range(48):
        n = (6, 8)[j % 2]
        count = 16500
        x = rng.normal(0, 0.19, (count, n * 3 + 14)).astype("f")
        x[:, 3 * n] += 1
        angles = rng.uniform(-np.pi, np.pi, count)
        x[:, -3] = np.cos(angles)
        x[:, -2] = np.sin(angles)
        p = rng.normal(0, 0.32, (count, n))
        perm = rng.permutation(n)
        while np.array_equal(perm, np.arange(n)):
            perm = rng.permutation(n)
        y = x.copy()
        for b in range(3):
            y[:, b * n : b * n + n] = x[:, b * n + perm]
        pp = p[:, perm].copy(order="C")
        w = weights[(3, 0)[j % 2]].copy()
        ww = w.copy()
        ww[2 : 2 + 16 * n] = w[2 : 2 + 16 * n].reshape(8, n, 2)[:, perm, :].reshape(-1)
        for arm in [0, 1 + j // 2 % 3, -1]:
            t = 1500 if arm == -1 else count
            a = call(x[:t], p[:t], w, arm)
            b = call(y[:t], pp[:t], ww, arm)
            errs.append(float(np.max(np.abs(a[:, perm] - b))))
            if arm == 0:
                tmp = np.empty_like(a)
                times.append(timer.bench(n, count, *run.ptr(x, p, tmp)))
                exact(tmp[:13499], a[:13499])
    assert max(errs) < 1e-12, max(errs)
    assert min(times) > 0 and max(times) < 0.2
    return max(errs), max(times)


def read(name):
    with (R / (name + ".csv")).open() as f:
        rd = csv.DictReader(f)
        assert rd.fieldnames
        return list(rd)


def compare(x, y):
    assert abs(float(x) - float(y)) < 1e-10, (x, y)


def stats(r, h, t, q):
    rows = read("oracle")
    assert len(rows) == 48 and not read("paired") and not read("per_seed")
    assert not (R / "infant_raw.npz").exists()
    s = json.loads((R / "summary.json").read_text())
    assert s["decision"] == "STOP_ORACLE" and s["advance"] is False
    assert s["part1"]["status"] == "NOT_RUN" and s["part1"]["infant_lives"] == 0
    assert (
        list(s["part1"]["arms"].values()) == [None] * 4 and s["part1"]["paired"] is None
    )
    assert r.shape == (48, 30, 48) and np.isfinite(r).all()
    assert not r[:, :, [5, 6, 7, 10, 11]].any()
    assert np.all(r[:, :, 36:44].sum(2) == 50)
    assert np.allclose(r[:, :, 28:36].sum(2), r[:, :, 0], rtol=0, atol=1e-11)
    v = r[:, :, 0].sum(axis=1) * 1000 / 1500
    up = r[:, :, 2].min(axis=1) > 0
    ok = up & (v >= 40)
    caps = r[:, :, 1].sum(axis=1)
    sense = ok & (caps > 0)
    assert (t > 0).all() and t.max() < 0.2
    names = ["front", "rear", "gain", "mask40", "healthy_Quad8", "healthy_Crawler6"]
    for j, name in enumerate(names):
        group = s["oracle"]["fields"][name]
        sl = slice(8 * j, 8 * j + 8)
        m = [10, 160, 0, 40, 0, 0][j]
        n = [8, 8, 8, 6, 8, 6][j]
        assert (r[sl, :, 4] == 200 * m.bit_count()).all()
        assert np.allclose(r[sl, :, 12:20], q["weights"][j, 0], rtol=0, atol=1e-13)
        assert np.allclose(r[sl, :, 20 : 20 + n], 1.0, rtol=0, atol=1e-13)
        assert np.ptp(r[sl, :, 44]) == 0.0
        k = q["chosen"][j]
        exact(q["weights"][j], q["finalists"][j, k])
        compare(np.max(np.abs(q["speeds"][j, k] - v[sl])), 0)
        exact(q["up"][j, k], r[sl, :, 2].min(1))
        scores = (q["speeds"][j] >= 40) & (q["up"][j] > 0)
        best = max(
            range(14),
            key=lambda z: (
                scores[z].sum(),
                np.clip(q["speeds"][j, z], -200, 200).mean(),
            ),
        )
        assert k == best
        compare(group["finalists_upright"], (q["up"][j] > 0).sum())
        compare(group["finalists_success"], scores.sum())
        for key, values in [
            ("ok", ok),
            ("upright", up),
            ("with_capture", sense),
            ("speed_pass", v >= 40),
            ("captures", caps),
            ("first3_upright", r[:, :3, 2].min(1) > 0),
        ]:
            compare(group[key], values[sl].sum())
        for i in range(sl.start, sl.stop):
            a = rows[i]
            x = r[i]
            assert (
                a["field"] == name
                and int(a["seed"]) == 8001 + i % 8
                and int(a["mask"]) == m
            )
            assert int(a["core"]) == int(j < 4) and int(a["winner"]) == k
            assert a["trace_sha256"] == h[i].tobytes().hex()
            assert (
                a["weight_sha256"]
                == hashlib.sha256(q["weights"][j].tobytes()).hexdigest()
            )
            assert a["first_failed_second"] == (
                "" if up[i] else str(np.argmax(x[:, 2] <= 0))
            )
            assert a["g_ratio"] == ("" if j >= 4 else "1.0")
            cnt = x[:, 36:44].sum(0)
            num = x[:, 28:36].sum(0)
            for key, val in dict(
                progress_mm_s=v[i],
                first3_mm_s=x[:3, 0].sum() * 1000 / 150,
                actual_xy_mm_s=x[:, 8].sum() / 30 * 1000,
                upright=up[i],
                min_up=min(x[:, 2]),
                min_substep=min(x[:, 3]),
                mean_up=x[:, 9].mean(),
                captures=caps[i],
                ok=ok[i],
                with_capture=sense[i],
                checks=6000 * m.bit_count(),
                max_torque=0,
                p99_ms=t[i],
                beta=q["weights"][j, 0],
                directions_observed=(cnt >= 50).sum(),
                directions_positive=((cnt >= 50) & (num * 1000 >= 40 * cnt)).sum(),
            ).items():
                compare(a[key], val)
        for key in [
            "progress_mm_s",
            "first3_mm_s",
            "actual_xy_mm_s",
            "beta",
            "mean_up",
            "directions_observed",
            "directions_positive",
        ]:
            compare(group[key], sum(float(a[key]) for a in rows[sl]) / 8)
    for key, val in dict(
        n=32,
        core=ok[:32].sum(),
        required=26,
        rate=ok[:32].mean(),
        upright=up[:32].sum(),
        with_capture=sense[:32].sum(),
        speed_pass=(v[:32] >= 40).sum(),
    ).items():
        compare(s["oracle"][key], val)
    assert ok[:32].sum() < 26
    return int(ok[:32].sum())


def decision(oracle, infant=None):
    # A failed Oracle closes the study before any infant data may be used.
    if oracle < 26:
        assert infant is None
        return 2
    if infant is None:
        raise ValueError("Missing required Part 1 replay")
    passed = (
        min(infant["pre_upright"]) >= 7
        and min(infant["health_mm_s"]) >= 80
        and infant["full"] >= 24
        and infant["full"] - infant["no_plastic"] >= 4
    )
    return 0 if passed else 2


def verify(record):
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    run.check()
    if not record:
        subprocess.run(["sha256sum", "--quiet", "-c", "checksums.sha256"], check=True)
    subprocess.run(["bash", "build.sh", "verify"], check=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            "bench.cpp",
            "-o",
            ".work/bench.so",
        ],
        check=True,
    )
    runner = run.Runner("verify", rngs())
    q = np.load(R / "search.npz")
    z = np.load(R / "oracle_raw.npz")
    # Regenerate every search round, every finalist and the 48 locked traces.
    replay = run.search(runner, False)
    for k in replay:
        exact(q[k], replay[k])
    jobs = [
        (f, 8001 + i, -1, j) for j, f in enumerate((0, 1, 2, 3, 5, 6)) for i in range(8)
    ]
    r, h, t = runner.run(jobs, q["weights"], 30, True)
    exact(z["blocks"], r)
    exact(z["sha"], h)
    assert (t > 0).all() and t.max() < 0.2
    count = stats(r, h, z["p99"], q)
    status = decision(count)
    # Verify derived failure diagnostics quoted in the report.
    hits = []
    prefix = []
    for x in r[:16]:
        assert x[:3, 2].min() > 0 and x[:3, 0].sum() / 0.15 >= 40
        if x[:, 2].min() <= 0:
            b = int(np.argmax(x[:, 2] <= 0))
            hits.append(x[:b, 1].sum())
            prefix.append(x[:b, 0].sum() * 20 / b)
    assert len(hits) == 14 and np.count_nonzero(hits) == 12
    assert round(min(prefix), 1) == 68.4 and round(max(prefix), 1) == 256.4
    err, bench = permutation(runner.lib, q["weights"])
    code = Path("circuit.hpp").read_text()
    import re

    assert not re.search(
        r"\b(solve|inverse|pinv|mask|field|mjData|mjModel)\b|\.bin|\bn\s*==|\bi\s*[%&]|\bi\s*<\s*\d",
        code,
    )
    assert not re.search(
        r"\.bin|\b(solve|inverse|pinv)\b",
        Path("main.cpp").read_text() + Path("run.py").read_text(),
    )
    fixed = dict(
        native="4.2.0",
        physics_bits=64,
        controller_bits=64,
        interface_bits=32,
        search_short_trials=24 * 24 * 6 * 6,
        search_long_trials=14 * 8 * 6,
        oracle_replay_lives=48,
        bit_exact_blocks=True,
        bit_exact_trace_hashes=True,
        search_arrays_bit_exact=True,
        world_streams_bit_exact=True,
        permutation_groups=48,
        permutation_max_abs=err,
        substep_zero_checks=int(r[:, :, 4].sum()),
        max_abs_torque=float(r[:, :, 10].max()),
        oracle_p99_max_ms=float(z["p99"].max()),
        oracle_updates=int(r[:, :, 5:8].sum()),
        oracle_exploration_energy=float(r[:, :, 11].sum()),
        oracle_score=count,
        engineering_executed="PASS",
        scientific="STOP_ORACLE",
        part1="NOT_RUN",
        online_latency_scope="synthetic only",
        return_code=status,
    )
    clocks = dict(
        replay_p99_max_ms=float(t.max()), synthetic_full_p99_max_ms=float(bench)
    )
    if record:
        (R / "audit.json").write_text(json.dumps({**fixed, **clocks}, indent=2) + "\n")
    else:
        audit = json.loads((R / "audit.json").read_text())
        for k, v in fixed.items():
            assert audit[k] == v
        for k in clocks:
            assert 0 < audit[k] < 0.2
    size = sum(p.stat().st_size for p in base.rglob("*") if p.is_file())
    assert size < 25_000_000
    print(json.dumps({**fixed, **clocks, "bytes": size}, indent=2))
    return status


if __name__ == "__main__":
    sys.exit(
        verify(sys.argv[1:] == ["--record"] and not Path("checksums.sha256").exists())
    )
