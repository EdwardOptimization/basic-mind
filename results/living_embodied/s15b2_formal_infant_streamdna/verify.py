#!/usr/bin/env python3
# ruff: noqa: E402
"""Independent native rebuild and replay. Exit 0 promotion, 2 scientific stop, 1 failed checks."""

import os
import sys
import subprocess
import tempfile
import csv
import json
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
if not __debug__:
    raise RuntimeError("Assertions required")
Path("tmp").mkdir(exist_ok=True)
os.environ.update(
    TMPDIR=str(Path("tmp").resolve()), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="32"
)
import ctypes as ct
import numpy as np
from evolve import F, R, library, ptr, check
from stats import develop, dump, publish, training, save
import time


def tests(lib, folder, g):
    shim = folder + "/probe.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            "probe.cpp",
            "-o",
            shim,
        ],
        check=True,
    )
    probe = ct.CDLL(shim)
    probe.balance_probe.restype = lib.sequence.restype = lib.cell.restype = None
    rng = np.random.default_rng(150125)

    def forward(x, eps):
        steps, n = eps.shape
        u = np.empty_like(eps)
        mu = np.empty((steps, 8))
        bal = np.empty((steps, 5))
        lib.sequence(n, steps, *map(ptr, [g, x, eps, u, mu, bal]))
        assert all(np.isfinite(a).all() for a in [u, mu, bal])
        return u, mu, bal

    worst = 0.0
    for i in range(48):
        n = (6, 7, 8, 9)[i % 4]
        obs = rng.normal(0, 0.18, (1200, 3 * n + 14)).astype("f")
        obs[:, 3 * n] += 0.96
        angle = rng.uniform(-np.pi, np.pi, len(obs))
        obs[:, -3:-1] = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        eps = rng.normal(size=(len(obs), n))
        p = rng.permutation(n)
        while (p == np.arange(n)).all():
            p = rng.permutation(n)
        y = obs.copy()
        for off in [0, n, 2 * n]:
            y[:, off : off + n] = obs[:, off + p]
        base = forward(obs, eps)[0]
        moved = forward(y, np.ascontiguousarray(eps[:, p]))[0]
        assert abs(base).max() > 1e-5
        worst = max(worst, float(abs(base[:, p] - moved).max()))
    assert worst < 1e-12
    axes = {}
    for axis in (1, 2, 4, 5):
        values = []
        for amount in [0, 0.125, -0.125]:
            n = 8
            x = np.zeros((1, 3 * n + 14), "f")
            x[0, 3 * n] = x[0, 3 * n + 11] = 1
            x[0, 3 * n + axis] = amount
            u, mu, bal = forward(x, np.zeros((1, n)))
            assert not u.any()
            out = np.empty(n)
            probe.balance_probe(n, ptr(g), ptr(x), ptr(out))
            values.append([mu[0], bal[0], out])
        response = {}
        for name, (zero, pos, neg) in zip(
            ["mu", "balance_inputs", "balance_action"], zip(*values)
        ):
            odd = float(abs(pos - neg).max() / 2)
            even = float(abs(pos + neg - 2 * zero).max())
            assert odd > 1e-10 and even < 1e-12
            response[name] = dict(odd=odd, even_error=even)
        axes[str(axis)] = response
    x = rng.normal(size=(100000, 6))
    x[:, 4:] = rng.uniform(0, 2, (len(x), 2))

    def f(z):
        y = np.empty((len(z), 3))
        lib.cell(len(z), ptr(g), ptr(z), ptr(y))
        return y

    pos = f(x)
    x[:, :4] *= -1
    residual = float(abs(pos + f(x)).max())
    x[:, :4] = 0
    drift = float(abs(f(x)).max())
    assert max(residual, drift) < 1e-12 and (np.std(pos, 0) > 1e-10).all()
    return dict(
        permutations=48,
        ticks_per_permutation=1200,
        max_action_error=worst,
        posture=axes,
        odd_trials=len(x),
        max_odd_error=residual,
        max_zero_drift=drift,
    )


def environment(first, count):
    assert (first, count) in [(8201, 16), (8217, 8), (8001, 8)]
    if first == 8001:
        check("frozen")
    raw = np.zeros((2 * count, 16500, 49))
    goals = np.zeros((2 * count, 2048, 2))
    for b, n in enumerate([8, 6]):
        for j in range(count):
            s = first + j
            k = b * count + j
            d = 14 + 3 * n
            r = np.random.default_rng(s + 20000)
            raw[k, :, :d] = r.standard_normal((16500, d)) * 0.0005
            raw[k, :, d : d + 3] = r.standard_normal((16500, 3)) * 0.2
            raw[k, 1500:3000, : d + 3] *= 10
            raw[k, :, 41 : 41 + n] = np.random.default_rng(s + 40000).standard_normal(
                (16500, n)
            )
            theta, dist = (
                np.random.default_rng(s)
                .uniform((-np.pi, 0.6), (np.pi, 1.0), (2048, 2))
                .T
            )
            goals[k, :, 0] = np.cos(theta) * dist
            goals[k, :, 1] = np.sin(theta) * dist
    return raw, goals


def replay(lib, env, jobs, g, length, dev=False, timing=None):
    jobs = np.ascontiguousarray(jobs, "i")
    g = np.ascontiguousarray(g, "f")
    assert jobs.shape == (len(jobs), 4) and g.shape == (len(g), 60)
    a = np.zeros((len(jobs), length, 24))
    digest = np.zeros((len(jobs), 32), "u1")
    t = np.zeros(len(jobs))
    lib.evaluate(
        len(jobs),
        ptr(jobs),
        ptr(env[0]),
        ptr(env[1]),
        ptr(g),
        length,
        ptr(a),
        ptr(digest) if dev or timing is not None else None,
        ptr(t) if dev or timing is not None else None,
    )
    read = length - 30 if length == 180 else 270
    assert np.isfinite(a).all() and not a[:, :, 8].any()
    step = np.arange(length)
    adapted = np.full(length, 50)
    adapted[read - 1] = 49
    adapted[read : read + 30] = 0
    assert (a[:, :, 5] == adapted).all()
    assert (
        a[:, :, 6] == adapted * np.logical_or(jobs[:, 2, None] != 1, step < 60)
    ).all()
    assert (
        a[:, :, 4]
        == 400 * ((jobs[:, 0, None] != 2) & (step >= 60) & (step < read + 30))
    ).all()
    assert (a[:, :, 3] <= a[:, :, 2]).all()
    if timing is not None:
        assert (t > 0).all() and max(t) < 0.2
        timing.extend(t.tolist())
    if dev:
        assert (t > 0).all() and max(t) < 0.2
        assert np.array_equal(a[:32, :60], a[32:64, :60])
        for arm in [0, 32, 64]:
            for field in [8, 16]:
                assert np.array_equal(
                    a[arm : arm + 8, :60, :11],
                    a[arm + field : arm + field + 8, :60, :11],
                )
        assert np.ptp(a[32:64, 60:, 15:19], axis=1).max() == 0.0
        assert np.ptp(a[:, 270:300, 10:19], axis=1).max() == 0.0
        return a, digest, t
    # Recover selection metrics from the new physics run.
    prog = a[:, :, 0] * 20
    up = np.minimum.accumulate(a[:, :, 2], axis=1) > 0

    def speed(i, j):
        return prog[:, i:j].mean(axis=1)

    p = speed(read, read + 30)
    return np.column_stack(
        [
            speed(10, 30),
            speed(30, 60),
            speed(60, read),
            p,
            speed(300, 330) if length == 330 else np.zeros(len(jobs)),
            up[:, 59],
            up.mean(1),
            up[:, -1],
            up[:, -1] & (p >= 40),
            a[:, :, 4].sum(1),
        ]
    )


def score(c):
    h, s, a, p, r, ok, survive, live, passed, _ = c.T
    return (
        52 * ok
        + 58 * survive
        + 80 * live
        + 55 * passed
        + 48 * np.tanh(s / 100)
        + 65 * np.tanh(a / 100)
        + 110 * np.tanh(p / 85)
        + 27 * np.tanh(r / 100)
    )


def ranking(c, n):
    h = c[:, 0].reshape(-1, 4, n)
    q = np.mean(h[:, :3], axis=(1, 2))
    w = np.mean(h[:, 3], axis=1)
    health = 47.5 * (np.tanh(q / 115) + np.tanh(w / 115))
    return (
        score(c).reshape(len(h), -1).mean(1)
        + health
        + 120 * np.tanh(np.minimum(q, w) / 115)
    )


def recover(lib, tr, rep, full):
    gen = np.random.default_rng(151011 + rep)
    env = environment(8201, 16)
    m = np.zeros(60)
    v = m.copy()
    sd = np.ones(60)
    timeline = list(csv.DictReader((R / "evolution.csv").open()))
    assert len(timeline) == 400
    timeline = timeline[200 * rep : 200 * (rep + 1)]
    secs = tr["secs"]
    assert list(secs) == [180] * 100 + [330] * 100
    short = (secs == 180).sum()
    assert (
        len(secs) == len(timeline)
        and 1 <= short <= 100
        and 1 <= len(secs) - short <= 100
    )
    assert (secs[:short] == 180).all() and (secs[short:] == 330).all()
    genes, centers, scores, metrics, scales = [
        tr[key] for key in ("genes", "centers", "scores", "c", "sd")
    ]
    for i, sec in enumerate(secs):
        z = gen.standard_normal((16, 60))
        g = (m + np.vstack((z, -z)) * sd).astype("f")
        assert np.array_equal(genes[i], g)
        jobs = [
            (f, (i + f * 5) % 16 + (16 if f == 3 else 0), 0, k)
            for k in range(32)
            for f in range(4)
        ]
        c = metrics[i]
        assert c.shape == (128, 10) and np.isfinite(c).all()
        assert np.array_equal(
            c[:, 9], np.tile([1, 1, 0, 1], 32) * (48000 if sec == 180 else 96000)
        )
        assert np.array_equal(c[:, 8], (c[:, 7] > 0) & (c[:, 3] >= 40))
        if full or i in (0, 99, 100, 199):
            assert np.array_equal(c, replay(lib, env, jobs, g, int(sec))), (
                "training",
                i,
            )
        y = ranking(c, 1)
        assert np.array_equal(y, scores[i])
        u = np.linspace(-0.5, 0.5, 32)[np.argsort(np.argsort(y, kind="stable"))]
        grad = ((u[:16] - u[16:])[:, None] * z / sd).mean(0)
        v = 0.82 * v + 0.20 * grad / (np.linalg.norm(grad) + 1e-20)
        v *= min(1, 0.46 / (np.linalg.norm(v) + 1e-20))
        m += v
        ds = (((u[:16] + u[16:]) * 0.5)[:, None] * (z**2 - 1)).mean(0)
        sd = np.clip(sd * np.exp(np.clip(0.32 * ds - 0.007, -0.065, 0.065)), 0.13, 1.35)
        assert np.array_equal(m.astype("f"), centers[i]) and np.array_equal(
            sd, scales[i]
        )
        expected = [
            rep,
            i,
            sec,
            y.mean(),
            y.max(),
            c[:, 0].reshape(32, 4)[:, :3].mean(),
            c[3::4, 0].mean(),
            *c[:, :9].mean(0),
            c[:, 9].sum(),
            sd.mean(),
        ]
        assert np.array_equal(
            expected, [float(val) for k, val in timeline[i].items() if k != "wall_s"]
        )
        if full and (i + 1) % 20 == 0:
            print("training replay", i + 1, flush=True)
    del env
    idx = np.rint(np.linspace(short, len(secs) - 1, min(len(secs) - short, 8))).astype(
        int
    )
    chosen = list(centers[idx])
    tags = ["mean_" + str(i) for i in idx]
    for j in np.argsort(-scores[short:].ravel(), kind="stable"):
        i, k = short + j // 32, j % 32
        if not any(np.array_equal(genes[i, k], x) for x in chosen):
            chosen.append(genes[i, k])
            tags.append(f"draw_{i}_{k}")
        if len(chosen) == len(idx) + 4:
            break
    assert np.array_equal(tr["candidates"], chosen) and np.array_equal(tr["tags"], tags)
    return chosen, [f"rep{rep}_{t}" for t in tags]


def validate_pool(lib, sel, full):
    chosen = []
    tags = []
    for rep in (0, 1):
        with np.load(R / f"training{rep}.npz") as tr:
            pool, names = recover(lib, tr, rep, full)
        chosen.extend(pool)
        tags.extend(names)
    assert len(chosen) == 24
    env = environment(8217, 8)
    jobs = [
        (f, j + 8 * (f == 3), 0, k)
        for k in range(len(chosen))
        for f in range(4)
        for j in range(8)
    ]
    timing = [] if int(sel["best"]) < 0 else None
    c = replay(lib, env, jobs, chosen, 330, timing=timing)
    scores = ranking(c, 8)
    assert np.array_equal(c, sel["c"]) and np.array_equal(scores, sel["values"])
    csvrows = list(csv.DictReader((R / "selection.csv").open()))
    assert len(csvrows) == 24
    allowed = []
    for idx, row in enumerate(csvrows):
        assert row["candidate"] == tags[idx]
        vals = c[idx * 32 : idx * 32 + 32]
        quad, cr = vals[:8], vals[24:]
        for j in (8, 16):
            assert np.array_equal(quad[:, [0, 5]], vals[j : j + 8, [0, 5]])
        q, w = quad[:, 0].mean(), cr[:, 0].mean()
        uq, uc = quad[:, 5].sum(), cr[:, 5].sum()
        ok = min(q, w) >= 80 and min(uq, uc) >= 7
        if ok:
            allowed.append(idx)
        expected = [
            scores[idx],
            q,
            w,
            uq,
            uc,
            int(ok),
            int(sel["best"] == idx),
            vals[:, 7].sum(),
            vals[:, 8].sum(),
            vals[:, 3].mean(),
        ]
        assert np.allclose(
            expected, [float(x) for x in list(row.values())[1:]], rtol=0, atol=1e-12
        )
    k = max(allowed, key=scores.__getitem__) if allowed else -1
    assert k == int(sel["best"])
    print(
        "selection replay",
        len(jobs),
        "eligible",
        len(allowed),
        "best",
        tags[k] if k >= 0 else None,
        flush=True,
    )
    return (chosen[k] if k >= 0 else None), timing


def audit_sources():
    src = Path("infant.hpp").read_text()
    import re

    for pat in [
        r"\b(?:field|body|mask|arm|seed|sec|timestep|solver|load|inverse|PPO|solve|fopen|ifstream|mjModel)\b",
        r"\b[ni]\s*(?:==|!=|%|&|>>|<<)",
        r"\b(?:if|switch)\s*\((?!adapt\)|plastic\))",
    ]:
        assert not re.search(pat, src), pat
    assert (
        "assert(d->qfrc_actuator[6 + i] == 0.)"
        in Path("../s15a_cpg_j_allocator/world.hpp").read_text()
    )
    assert "-O3 -ffp-contract=off" in Path("build.sh").read_text()
    for name in ("infant.hpp", "main.cpp", "build.sh", "probe.cpp"):
        assert (
            Path(name).read_bytes()
            == (Path("../s15b1_evolved_infant_streamdna") / name).read_bytes()
        )
    assert sum(f.stat().st_size for f in Path(".").rglob("*") if f.is_file()) < 30000000


def permutation_p(d, rank):
    # Independently count both tails via the coefficients of the generating polynomial.
    d = np.asarray(d)
    d = d[d != 0]
    if not len(d):
        return 1.0
    a = np.abs(d)
    if rank:
        weights = [int(2 * np.sum(a < val) + 1 + np.sum(a == val)) for val in a]
    else:
        weights = [int(val) for val in a]
    target = abs(int(np.dot(weights, np.sign(d))))
    total = sum(weights)
    if target == 0:
        return 1.0
    # Pack counts in independent integer slots wide enough that no carries cross slots.
    width = len(d) + 1
    poly = 1
    for k in weights:
        poly += poly << (width * k)
    keep = (total - target) // 2
    mod = (1 << width) - 1
    tail = (poly & ((1 << (width * (keep + 1))) - 1)) % mod
    return 2 * tail / (1 << len(d))


def independent_stats(rows, arms, fields, n, stats, pairs):
    from scipy.stats import binomtest
    from itertools import combinations

    assert len(rows) == len(arms) * len(fields) * n

    def col(name):
        return np.array([z[name] for z in rows]).reshape(len(arms), len(fields), n)

    v = col("read")
    family = []
    counter = 0
    for mode, key in [("main", "success"), ("strict", "with_capture")]:
        p = col(key).astype(int)
        for k, name in enumerate([*fields, "core_pooled", "core_all4"]):
            if name == "core_pooled":
                ok = p[:, :4].reshape(len(arms), -1)
                read = v[:, :4].reshape(len(arms), -1)
            elif name == "core_all4":
                ok = p[:, :4].all(1).astype(int)
                read = v[:, :4].mean(1)
            else:
                ok, read = p[:, k], v[:, k]
            for i, a in enumerate(arms):
                rec = stats[a][name]
                assert (
                    rec[key] == ok[i].sum()
                    and abs(rec["read"] - read[i].mean()) < 1e-10
                )
                ci = binomtest(int(ok[i].sum()), len(ok[i])).proportion_ci(
                    method="wilson"
                )
                assert np.allclose(rec[key + "_ci95"], ci, atol=1e-13, rtol=0)
            for i, j in combinations(range(len(arms)), 2):
                row = pairs[counter]
                counter += 1
                assert (row["mode"], row["field"], row["arm"], row["reference"]) == (
                    mode,
                    name,
                    arms[i],
                    arms[j],
                )
                d = ok[i] - ok[j]
                dv = read[i] - read[j]
                w, loss = int(sum(d == 1)), int(sum(d == -1))
                assert (row["wins"], row["losses"], row["net"]) == (w, loss, w - loss)
                assert abs(row["delta_read"] - dv.mean()) < 1e-10
                pv = dict(
                    mcnemar=binomtest(w, w + loss).pvalue if w + loss else 1.0,
                    wilcoxon=permutation_p(dv, True),
                )
                if name == "core_pooled":
                    pv["cluster"] = permutation_p(d.reshape(4, n).sum(0), False)
                for test, prob in pv.items():
                    assert abs(row[test] - prob) < 1e-13
                    family.append((prob, row[test + "_holm"]))
    assert counter == len(pairs) and all(z["family_size"] == len(family) for z in pairs)
    raw, adj = np.array(sorted(family)).T
    chk = np.minimum(1.0, np.maximum.accumulate(raw * np.arange(len(raw), 0, -1)))
    assert np.allclose(chk, adj, rtol=0, atol=1e-12)


def verify_dev(lib, g):
    from stats import ARMS, FIELDS

    check("dev")
    jobs = [
        [k, i + 8 * (k == 3), arm, int(arm == 2)]
        for arm in range(3)
        for k in range(4)
        for i in range(8)
    ]
    random = np.random.default_rng(151010).normal(size=60).astype("f")
    x, h, t = replay(lib, environment(8001, 8), jobs, [g, random], 330, True)
    with np.load(R / "dev.npz") as data:
        assert np.array_equal(jobs, data["jobs"])
        assert np.array_equal(x, data["rows"]) and np.array_equal(h, data["digest"])
        orig = data["latency"]
        assert (orig > 0).all() and max(orig) < 0.2
    summary, rows, pairs = develop()
    health = (x[:, 10:30, 0] * 20).mean(1)
    up = x[:, :, 2].min(1) > 0
    progress = x[:, 270:300, 0].sum(1) / 1.5
    success = up & (progress >= 40)
    strict = success & (x[:, 270:300, 1].sum(1) > 0)
    for i, z in enumerate(rows):
        assert (z["arm"], z["field"], z["seed"]) == (
            ARMS[i // 32],
            FIELDS[i // 8 % 4],
            8001 + i % 8,
        )
        assert (z["upright"], z["success"], z["with_capture"]) == (
            up[i],
            success[i],
            strict[i],
        )
        assert (
            abs(z["read"] - progress[i]) < 1e-10
            and abs(z["health"] - health[i]) < 1e-10
        )
    independent_stats(rows, ARMS, FIELDS, 8, summary["dev"], pairs)
    full, no, rnd = success.reshape(3, 32).sum(1)
    passed = bool(
        full >= 24
        and full - no >= 6
        and full - rnd >= 12
        and all(
            (x[i : i + 8, :60, 2].min(1) > 0).sum() >= 7
            and health[i : i + 8].mean() >= 80
            for i in (0, 24)
        )
    )
    assert passed == summary["gate1"]["science_pass"]
    evidence = dict(
        gate1_pass=passed,
        dev_digest_matches=96,
        dev_torque_checks=int(x[:, :, 4].sum()),
        paired_preinjury_identical=True,
        readonly_snapshot_asserted=True,
        max_original_p99_ms=float(orig.max()),
        max_replay_p99_ms=float(t.max()),
    )
    print("dev", full, no, rnd, summary["gate1"], flush=True)
    return summary, rows, pairs, evidence


def unselected(lib, folder, times, summary_audit, write):
    assert not any(
        Path(k).exists()
        for k in ("LOCK.md", "frozen.sha256", "dev.sha256", F, R / "dev.npz")
    )
    stats = training()
    assert stats["discovered"] == 0 and not stats["winner"]
    sample = {}
    for rep in (0, 1):
        with np.load(R / f"training{rep}.npz") as f:
            g = f["centers"][-1].copy()
        sample[f"rep{rep}_mean_199"] = tests(lib, folder, g)
    summary_audit.update(
        tests_on_last_centers=sample,
        selection_replay_p99_max_ms=max(times),
        gate1_pass=False,
        dev_digest_matches=0,
    )
    summary = dict(
        stage="S1.5-B2",
        training=stats,
        payload_bytes=240,
        gate1=None,
        dev=None,
        blind_opened=False,
        gate2=None,
        stop="no_eligible_candidate",
    )
    save("summary.json", dump(summary), write)
    for name in ("dev_per_seed.csv", "blind_per_seed.csv"):
        save(name, "arm,field,seed,upright,read,captures,success,with_capture\n", write)
    save(
        "paired_holm.csv",
        "split,mode,arm,reference,field,n,wins,losses,mcnemar,wilcoxon,mcnemar_holm,wilcoxon_holm\n",
        write,
    )
    return 2


def audited_run(write, full):
    for key in ("initial", "protocol", "training", "analysis"):
        check(key)
    audit_sources()
    if F.exists():
        check("frozen")
    else:
        check("selection")
    evidence = dict(
        engineering_pass=True,
        mujoco="4.2.0",
        physics_bits=64,
        gene_dtype="float32",
        genes=60,
        payload_bytes=240,
        zero_birth_asserted=True,
        channel_symmetry_source_scan=True,
        max_abs_disconnected_torque=0.0,
        training_generations_reconstructed=400,
        training_lives_accounted=51200,
        training_default_native_replays=1024,
        selection_native_replays=768,
        blind_opened=False,
        training_torque_checks=0,
    )
    for rep in (0, 1):
        with np.load(R / f"training{rep}.npz") as tr:
            evidence["training_torque_checks"] += int(tr["c"][:, :, 9].sum())
    with (
        tempfile.TemporaryDirectory(dir="tmp") as folder,
        np.load(R / "selection.npz") as sel,
    ):
        lib = library(folder + "/replay.so")
        champion, times = validate_pool(lib, sel, full)
        evidence["selection_torque_checks"] = int(sel["c"][:, 9].sum())
        if champion is None:
            status = unselected(lib, folder, times, evidence, write)
        else:
            with np.load(F) as data:
                assert data.files == ["g"]
                g = data["g"]
            assert (
                g.shape == (60,)
                and g.dtype == np.float32
                and g.nbytes == 240
                and F.stat().st_size <= 512
            )
            assert np.isfinite(g).all() and np.array_equal(g, champion)
            evidence.update(npz_bytes=F.stat().st_size, tests=tests(lib, folder, g))
            summary, dev, pairs, ev = verify_dev(lib, g)
            evidence.update(ev)
            blind = []
            if evidence["gate1_pass"]:
                if not Path("LOCK.md").exists():
                    assert write
                    status = 3
                else:
                    from formal_verify import verify_blind

                    status, blind = verify_blind(
                        folder, g, summary, pairs, evidence, write
                    )
            else:
                assert not Path("LOCK.md").exists()
                status = 2
            publish(summary, dev, pairs, blind, write)
    if write:
        save("audit.json", dump(evidence), True)
    else:
        saved = json.loads((R / "audit.json").read_text())
        for key in [
            "max_replay_p99_ms",
            "selection_replay_p99_max_ms",
            "blind_replay_max_p99_ms",
        ]:
            if key in evidence:
                assert 0 < saved[key] < 0.2 and 0 < evidence[key] < 0.2
                print("replay", key, evidence[key])
                evidence[key] = saved[key]
        assert evidence == saved
    audit_sources()
    return status


def main():
    start = time.monotonic()
    args = sys.argv[1:]
    assert args in ([], ["--record"], ["--full-training"])
    write = args == ["--record"]
    if write:
        assert not Path("checksums.sha256").exists()
    else:
        check("checksums")
    status = audited_run(write, args == ["--full-training"])
    if not write:
        check("checksums")
    print(
        "Engineering PASS | science exit",
        status,
        "| seconds",
        round(time.monotonic() - start, 2),
        flush=True,
    )
    return status


if __name__ == "__main__":
    sys.exit(main())
