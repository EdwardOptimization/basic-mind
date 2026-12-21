#!/usr/bin/env python3
# ruff: noqa: E402
"""Independent native rebuild and replay. Default exit 2 requires a verified Gate 1 science stop."""

import os
import sys
import subprocess
import tempfile
import csv
import json
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
v = Path("../../../.venvs/gpu_physics").resolve()
if Path(sys.prefix) != v or not sys.flags.dont_write_bytecode or sys.flags.isolated:
    os.execv(
        str(v / "bin/python"), [str(v / "bin/python"), "-B", "verify.py", *sys.argv[1:]]
    )
if not __debug__:
    raise RuntimeError("Assertions required")
Path("tmp").mkdir(exist_ok=True)
os.environ.update(
    TMPDIR=str(Path("tmp").resolve()), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="32"
)
import ctypes as ct
import numpy as np
from evolve import F, R, library, ptr, check
from stats import produce, dump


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


def replay(lib, env, jobs, g, length, dev=False):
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
        ptr(digest) if dev else None,
        ptr(t) if dev else None,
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
        + 95 * np.tanh(h / 115)
        + 48 * np.tanh(s / 100)
        + 65 * np.tanh(a / 100)
        + 110 * np.tanh(p / 85)
        + 27 * np.tanh(r / 100)
    )


def recover(lib, tr, sel, champion):
    gen = np.random.default_rng(151011)
    env = environment(8201, 16)
    m = np.zeros(60)
    v = m.copy()
    sd = np.ones(60)
    timeline = list(csv.DictReader((R / "evolution.csv").open()))
    secs = tr["secs"]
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
        c = replay(lib, env, jobs, g, int(sec))
        assert np.array_equal(c, metrics[i]), ("training", i)
        y = score(c).reshape(32, 4).mean(1)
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
            i,
            sec,
            y.mean(),
            y.max(),
            *c[:, :9].mean(0),
            c[:, 9].sum(),
            sd.mean(),
        ]
        assert np.array_equal(
            expected, [float(val) for k, val in timeline[i].items() if k != "wall_s"]
        )
        if (i + 1) % 20 == 0:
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
    env = environment(8217, 8)
    jobs = [
        (f, j + 8 * (f == 3), 0, k)
        for k in range(len(chosen))
        for f in range(4)
        for j in range(8)
    ]
    c = replay(lib, env, jobs, chosen, 330)
    scores = score(c).reshape(len(chosen), 32).mean(1)
    assert np.array_equal(c, sel["c"]) and np.array_equal(scores, sel["values"])
    assert scores.argmax() == int(sel["best"]) and np.array_equal(
        chosen[scores.argmax()], champion
    )
    print("selection replay", len(jobs), tags[scores.argmax()], flush=True)


def independent_endpoints(x, summary):
    from scipy.stats import binomtest, rankdata
    from itertools import product
    from stats import ARMS, FIELDS

    healthy = (x[:, 10:30, 0] * 20).mean(1)
    up = x[:, :, 2].min(1) > 0
    read = x[:, 270:300, 0].sum(1) / 1.5
    passed = up & (read >= 40)
    caught = passed & (x[:, 270:300, 1].sum(1) > 0)
    assert len(passed) == 96
    for j, name in enumerate(ARMS):
        for k, field in enumerate(FIELDS):
            z = summary["arms"][name]["fields"][field]
            a = slice(32 * j + k * 8, 32 * j + k * 8 + 8)
            assert [up[a].sum(), passed[a].sum(), caught[a].sum()] == [
                z["upright"],
                z["success"],
                z["with_capture"],
            ]
            assert abs(read[a].mean() - z["read"]) < 1e-10
    for i, body in [(0, "Quad8"), (24, "Crawler6")]:
        h = summary["gate1"]["health"][body]
        assert h["up60"] == (x[i : i + 8, :60, 2].min(1) > 0).sum()
        assert abs(h["mm_s"] - healthy[i : i + 8].mean()) < 1e-10
    pairs = list(csv.DictReader((R / "paired.csv").open()))
    assert len(pairs) == 10
    pv = []
    for ii, row in enumerate(pairs):
        j, k = 1 + ii // 5, ii % 5
        a = np.arange(32) if k == 4 else np.arange(8 * k, 8 * k + 8)
        b = a + 32 * j
        w = sum(passed[a] & ~passed[b])
        loss = sum(~passed[a] & passed[b])
        assert [w, loss, w - loss] == [
            int(row[key]) for key in ("wins", "losses", "net")
        ]
        d = read[a] - read[b]
        assert abs(d.mean() - float(row["delta_read"])) < 1e-10
        if k == 4:
            continue
        d = d[d != 0]
        ranks = rankdata(abs(d))
        pp = np.mean(
            [
                abs(np.asarray(signs) @ ranks) >= abs(np.sign(d) @ ranks)
                for signs in product([-1, 1], repeat=len(d))
            ]
        )
        for key, val in [
            ("mcnemar", binomtest(w, w + loss).pvalue if w + loss else 1.0),
            ("wilcoxon", pp),
        ]:
            assert abs(float(row[key]) - val) < 1e-12
            pv.append((float(val), float(row[key + "_holm"])))
    adj = 0.0
    for i, (v, corrected) in enumerate(sorted(pv)):
        adj = min(1.0, max(adj, v * (len(pv) - i)))
        assert abs(corrected - adj) < 1e-12
    f, n, r = passed.reshape(3, 32).sum(1)
    return bool(
        f >= 24
        and f - n >= 6
        and f - r >= 12
        and all(
            (x[i : i + 8, :60, 2].min(1) > 0).sum() >= 7
            and healthy[i : i + 8].mean() >= 80
            for i in [0, 24]
        )
    )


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
    assert not Path("LOCK.md").exists()
    assert sum(f.stat().st_size for f in Path(".").rglob("*") if f.is_file()) < 30000000


def hashes():
    for name in ["initial", "protocol", "training", "frozen", "dev"]:
        check(name)


def main():
    record = sys.argv[1:] == ["--record"]
    if not record and sys.argv[1:]:
        raise ValueError("expected no arguments")
    if not record:
        check("checksums")
    hashes()
    audit_sources()
    with np.load(F) as data:
        assert data.files == ["g"]
        g = data["g"]
    assert (
        g.shape == (60,)
        and np.isfinite(g).all()
        and g.dtype == np.float32
        and g.nbytes <= 512
        and F.stat().st_size <= 512
    )
    summary = produce(record)
    from diagnose import diagnostics

    diagnostics(record)
    with (
        tempfile.TemporaryDirectory(dir="tmp") as folder,
        np.load(R / "training.npz") as tr,
        np.load(R / "selection.npz") as sel,
        np.load(R / "dev.npz") as data,
    ):
        lib = library(folder + "/replay.so")
        math = tests(lib, folder, g)
        print("math", dump(math), flush=True)
        recover(lib, tr, sel, g)
        jobs = [
            [k, i + 8 * (k == 3), arm, int(arm == 2)]
            for arm in range(3)
            for k in range(4)
            for i in range(8)
        ]
        assert np.array_equal(jobs, data["jobs"])
        random = np.random.default_rng(151010).normal(size=60).astype("f")
        x, h, t = replay(lib, environment(8001, 8), jobs, [g, random], 330, True)
        assert np.array_equal(x, data["rows"]) and np.array_equal(h, data["digest"])
        orig = data["latency"]
        assert (orig > 0).all() and max(orig) < 0.2
        science = independent_endpoints(x, summary)
        assert science == summary["gate1"]["science_pass"]
        a = dict(
            engineering_pass=True,
            mujoco="4.2.0",
            physics_bits=64,
            gene_dtype="float32",
            genes=60,
            payload_bytes=g.nbytes,
            npz_bytes=F.stat().st_size,
            zero_birth_asserted=True,
            readonly_snapshot_asserted=True,
            paired_preinjury_identical=True,
            channel_symmetry_source_scan=True,
            tests=math,
            torque_checks=dict(
                training=int(tr["c"][:, :, 9].sum()),
                selection=int(sel["c"][:, 9].sum()),
                gate1=int(x[:, :, 4].sum()),
            ),
            max_abs_disconnected_torque=0.0,
            max_original_p99_ms=float(orig.max()),
            max_replay_p99_ms=float(t.max()),
            life_replays=dict(
                training=int(tr["c"].shape[0] * 128), selection=len(sel["c"]), gate1=96
            ),
            dev_digest_matches=96,
            gate1_pass=science,
            blind_opened=False,
            initial_protocol_training_frozen_dev_hashes=True,
        )
    hashes()
    if record:
        (R / "audit.json").write_text(dump(a))
    else:
        saved = json.loads((R / "audit.json").read_text())
        assert 0 < saved["max_replay_p99_ms"] < 0.2
        a["max_replay_p99_ms"] = saved["max_replay_p99_ms"]
        assert a == saved
        check("checksums")
    audit_sources()
    print(
        "PASS engineering and full replay. Max replay p99 ms",
        float(t.max()),
        flush=True,
    )
    if science:
        print("Gate 1 passed, pending locked Gate 2.")
        return 3
    print("STOP Gate 1. Blind evaluation sealed.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
