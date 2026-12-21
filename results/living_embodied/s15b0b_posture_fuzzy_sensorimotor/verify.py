"""Run python3 -IB verify.py. No writes outside the experiment."""

import sys, os
from pathlib import Path

root = Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0, str(root))
os.environ["TMPDIR"] = str(root / ".work")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from engine import Engine, check, ptr, np, fields, arms, oracle_fields, R
import infant, oracle, stats, hashlib, csv, json, re, subprocess, tempfile


def recreate():
    weather = np.zeros((16, 16500, 41))
    goals = np.empty((16, 2048, 2))
    for i in range(16):
        d = [38, 32][i // 8]
        s = 8001 + i % 8
        rand = np.random.default_rng(20000 + s)
        weather[i, :, :d] = rand.standard_normal((16500, d)) * 0.0005
        weather[i, :, d : d + 3] = rand.standard_normal((16500, 3)) * 0.2
        weather[i, 1500:3000] *= 10
        angle, r = (
            np.random.default_rng(s)
            .uniform([-np.pi, 0.6], [np.pi, 1.0], size=(2048, 2))
            .T
        )
        goals[i, :, 0] = np.cos(angle) * r
        goals[i, :, 1] = np.sin(angle) * r
    return weather, goals


def unit(lib, theta, hp):
    rng = np.random.default_rng(114520)
    worst = 0.0
    latency = 0.0
    response = {}
    even = 0.0
    wbal_error = 0.0

    def run(a, x, p, w):
        nt, n = p.shape
        act = np.empty((nt, n))
        mus = np.empty((nt, 8))
        ms = np.empty(nt)
        args = [np.ascontiguousarray(t) for t in (x, p, w, act, hp, mus, ms)]
        lib.perm_test(n, nt, a, *map(ptr, args))
        assert np.isfinite(act).all() and np.isfinite(mus).all()
        return act, mus, float(np.sort(ms)[int(0.99 * nt)])

    for trial in range(48):
        n = (8, 6)[trial % 2]
        ticks = 16500 if trial < 4 else 3200
        x = rng.normal(0, 0.14, (ticks, 3 * n + 14)).astype("f")
        x[:, 3 * n] = 0.98
        p = rng.normal(0, 0.08, (ticks, n))
        perm = rng.permutation(n)
        while np.all(perm == np.arange(n)):
            perm = rng.permutation(n)
        xx = x.copy()
        for i in range(0, 3 * n, n):
            xx[:, i : i + n] = x[:, i + perm]
        w = theta[(0, 3, 1, 5, 2, 3, 4, 5)[trial % 8]].copy()
        wp = w.copy()
        wp[2:].reshape(8, 21)[:n] = w[2:].reshape(8, 21)[perm]
        for arm in (-1, 0, 1, 2, 3):
            y, _, m = run(arm, x, p, w)
            yy, _, mm = run(arm, xx, p[:, perm], wp)
            worst = max(worst, float(np.max(np.abs(y[:, perm] - yy))))
            latency = max(latency, m, mm)
    assert worst < 1e-12 and latency < 0.2, (worst, latency)
    for index in range(-2, 6):
        n = 6 if index in (-2, 3, 5) else 8
        x = np.zeros((1, 3 * n + 14), "f")
        x[0, 3 * n] = x[0, 3 * n + 11] = 1
        p = np.zeros((1, n))
        w = theta[max(0, index)].copy()
        arm = 0 if index < 0 else -1
        _, base, _ = run(arm, x, p, w)
        for j in (1, 2, 4, 5):
            z = x.copy()
            z[0, 3 * n + j] = 0.125
            _, plus, _ = run(arm, z, p, w)
            z[0, 3 * n + j] = -0.125
            _, minus, _ = run(arm, z, p, w)
            odd = float(np.max(abs(plus - minus)) * 0.5)
            residual = float(np.max(abs(plus + minus - 2 * base)))
            assert odd > 1e-6 and residual < 1e-12, (j, odd, residual)
            even = max(even, residual)
            response[str(j)] = min(response.get(str(j), 1.0), odd)
        # Isolate the balance term from oscillator and membership.
        w[2:].reshape(8, 21)[:, :16] = 0
        for j in (1, 2, 4, 5, 6):
            z = x.copy()
            z[0, 3 * n + j] = 0.125
            pos = run(-1, z, p, w)[0]
            z[0, 3 * n + j] *= -1
            neg = run(-1, z, p, w)[0]
            expected = np.tanh(
                w[2:].reshape(8, 21)[:n, 16 + (1, 2, 4, 5, 6).index(j)]
                * (0.125 if j < 4 else 0.025)
                / 1.001
            )
            wbal_error = max(
                wbal_error,
                float(abs(pos + neg).max()),
                float(abs(pos[0] - expected).max()),
            )
            assert abs(pos).max() > 1e-6 and wbal_error < 1e-12
    return dict(
        permutations=48,
        max_action_error=worst,
        synthetic_p99_ms=latency,
        mu_min_odd=response,
        mu_max_even_residual=even,
        balance_max_error=wbal_error,
    )


def match_arrays(saved, rerun):
    assert set(saved) == set(rerun)
    for key in saved:
        a, b = saved[key], rerun[key]
        assert a.shape == b.shape and a.dtype == b.dtype
        if key in ("maxms", "p99"):
            for v in (a, b):
                assert 0 < v.min() and v.max() < 0.2
        else:
            assert a.tobytes() == b.tobytes(), key


def audit_rows(z, is_life):
    x = z["rows"]
    jobs = (
        [(f, s, a, 0) for a in range(4) for f in range(5) for s in range(8001, 8009)]
        if is_life
        else [
            (f, s, -1, k)
            for k, f in enumerate([0, 1, 2, 3, 5, 6])
            for s in range(8001, 8009)
        ]
    )
    assert np.array_equal(z["tasks"], jobs) and x.shape == (
        len(jobs),
        330 if is_life else 30,
        48,
    )
    assert not x[:, :, 10].any() and np.isfinite(x).all()
    assert (x[:, :, 36:44].sum(2) == 50).all() and (x[:, :, 3] <= x[:, :, 2]).all()
    assert np.allclose(x[:, :, 28:36].sum(2), x[:, :, 0], atol=1e-11, rtol=0)
    for (f, s, a, _), r in zip(jobs, x):
        counts = np.zeros(len(r))
        counts[60 : 300 if is_life else None] = 0
        counts[slice(60, 300) if is_life else slice(None)] = (
            200 * [10, 160, 0, 40, 32, 0, 0][f].bit_count()
        )
        assert np.array_equal(counts, r[:, 4])
        if not is_life:
            assert not r[:, 5:8].any() and not r[:, 11].any()
            continue
        expect = np.full((330, 3), 50)
        expect[269] = 49
        expect[270:300] = 0
        if a == 1:
            expect[60:, 1] = 0
        if a == 3:
            expect[60:, 2] = 0
        assert np.array_equal(expect, r[:, 5:8]) and not r[270:300, 11].any()
        assert (r[expect[:, 0] > 0, 11] > 0).all()
        assert np.all(r[270:300, 12:28] == r[270, 12:28]) and np.all(
            r[270:300, 44:47] == r[270, 44:47]
        )
        if a == 1:
            assert np.all(r[60:, 12:20] == r[60, 12:20])
        if a == 3:
            assert np.all(r[60:, [44, 46]] == r[60, [44, 46]])
    if is_life:
        assert np.array_equal(x[:40, :60], x[40:80, :60]) and np.array_equal(
            x[:40, :60], x[120:, :60]
        )
        for a in x.reshape(4, 5, 8, 330, 48):
            for i, j in [(0, 1), (0, 2), (3, 4)]:
                assert np.array_equal(a[i, :, :60], a[j, :, :60])
    return int(x[:, :, 4].sum())


def read_csv(name, records):
    with (R / name).open() as h:
        rows = list(csv.DictReader(h))
    assert rows == [
        {k: "" if v is None else str(v) for k, v in r.items()} for r in records
    ]


def crosscheck(o, l):
    from diagnostic import tables

    for name, head, rows in tables():
        read_csv(name + ".csv", [dict(zip(head, row)) for row in rows])
    ro, rl = stats.metrics(o), stats.metrics(l)
    p = stats.paired(rl)
    for f, rows in zip(["oracle.csv", "per_seed.csv", "paired.csv"], [ro, rl, p]):
        read_csv(f, rows)
    s = json.loads((R / "summary.json").read_text())
    assert s == stats.summary(ro, rl, p)
    for data, rows, life in [(o, ro, False), (l, rl, True)]:
        x = data["rows"]
        sub = x[:, 270:300] if life else x
        progress = sub[:, :, 0].sum(1) / 1.5
        up = (x[:, :, 2] > 0).all(1)
        ok = up & (progress >= 40)
        cap = ok & (sub[:, :, 1].sum(1) > 0)
        assert np.array_equal(ok, [r["ok"] for r in rows]) and np.array_equal(
            cap, [r["with_capture"] for r in rows]
        )
        assert np.allclose(progress, [r["progress"] for r in rows], atol=1e-10, rtol=0)
        if not life:
            assert ok[:32].sum() >= 26 and up[32:].reshape(2, 8).sum(1).min() >= 7
        else:
            c = ok.reshape(4, 40)[:, :32]
            for a in range(1, 4):
                d = s["full_minus"][arms[a]]["core"]
                assert (
                    d["wins"] == (c[0] & ~c[a]).sum()
                    and d["losses"] == (~c[0] & c[a]).sum()
                )
            idx = np.r_[0:8, 24:32]
            health = x[idx, 10:30, 0].mean(1).reshape(2, 8).mean(1) * 20
            stable = (x[idx, :60, 2].min(1) > 0).reshape(2, 8).sum(1)
            gates = [
                True,
                True,
                stable.min() >= 7,
                health.min() >= 80,
                c[0].sum() >= 24,
                c[0].sum() - c[3].sum() >= 4,
            ]
            assert list(s["gates"].values()) == gates and s["scientific_pass"] == all(
                gates
            )
    return s["scientific_pass"]


def manifest():
    return sorted(
        str(p)
        for p in Path(".").rglob("*")
        if p.is_file()
        and p.parts[0] not in (".work", ".mpl", ".cache", "__pycache__")
        and p.name != "checksums.sha256"
    )


def size():
    return sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file())


def verify(first=False):
    assert __debug__
    check("initial", "inputs", "protocol", "infant", "execution")
    if not first:
        check("checksums")
        assert manifest() == [
            r.split("  ", 1)[1]
            for r in Path("checksums.sha256").read_text().splitlines()
        ]
    else:
        assert not (R / "audit.json").exists()
    code = Path("circuit.hpp").read_text()
    assert not re.search(
        r"\b(solve|inverse|pinv|body|mask|field|seed|arm)\b|\bn\s*==|\bi\s*(==|%|&)|\.(?:bin)\b",
        code,
    )
    assert (
        "assert(d->qfrc_actuator[6 + i] == 0.);"
        in Path("../s15a_cpg_j_allocator/world.hpp").read_text()
    )
    assert (
        "static_assert(sizeof(mjtNum) == 8)"
        in Path("../s15a_cpg_j_allocator/world.hpp").read_text()
    )
    Path(".work").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=".work") as td:
        e = Engine(str(Path(td).resolve() / "independent.so"), recreate)
        saved, original, cal, life = [
            dict(np.load(R / (f + ".npz")))
            for f in ["search", "oracle_raw", "calibration", "life_raw"]
        ]
        u = unit(e.lib, saved["theta"], cal["grid"][cal["winner"]])
        print("unit", u, flush=True)
        fresh = oracle.search(e)
        match_arrays(saved, fresh)
        for i, f in enumerate(oracle_fields):
            a = fresh["score" + str(f)]

            def ranking(j):
                v, up, _ = a[j].T
                good = sum((v >= 40) & (up > 0))
                standing = sum(up > 0)
                return (
                    *((standing, good) if f >= 5 else (good, standing)),
                    v.clip(max=135).mean() + 0.3 * v.min() + 25 * up.mean(),
                )

            k = max(range(len(a)), key=ranking)
            assert np.array_equal(fresh["theta"][i], fresh["final" + str(f)][k])
        replay = oracle.record(e, fresh)
        match_arrays(original, replay)
        assert oracle.passed(replay)
        for i, f in enumerate(oracle_fields):
            x = replay["rows"][8 * i : 8 * i + 8]
            assert any(
                np.array_equal(v[:, 0], x[:, :, 0].mean(1) * 20)
                and np.array_equal(v[:, 1], x[:, :, 2].min(1))
                and np.array_equal(v[:, 2], x[:, :, 1].sum(1))
                for v in fresh["score" + str(f)]
            )
        base = infant.probes()
        rec = infant.calibrate(e, base)
        match_arrays(cal, rec)
        row = int(rec["winner"])
        hp = rec["grid"][row]
        assert (
            f"（零基）{row}。学习率 {hp[0]}，速度阻尼 {hp[1]}，探索标准差 {hp[2]}"
            in Path("LOCK.md").read_text()
        )
        full = infant.formal(e, base, hp)
        match_arrays(life, full)
        assert np.array_equal(
            rec["rows"][row], full["rows"][np.r_[0:8, 24:32], :60, :11]
        )
        # Compare statistics against replay using original wall times only.
        torque = [audit_rows(replay, False), audit_rows(full, True)]
        science = crosscheck(
            dict(replay, p99=original["p99"]), dict(full, p99=life["p99"])
        )
        assert size() < 25000000
        clock = dict(
            screen_record=float(saved["maxms"]), screen_replay=float(fresh["maxms"])
        )
        for k, z in [
            ("oracle_record", original),
            ("oracle_replay", replay),
            ("calibration_record", cal),
            ("calibration_replay", rec),
            ("life_record", life),
            ("life_replay", full),
        ]:
            clock[k] = float(z["p99"].max())
        result = dict(
            engineering_pass=True,
            scientific_pass=science,
            exit_code=0 if science else 2,
            MuJoCo="4.2.0 CPU FP64",
            zero_torque_checks=dict(oracle=torque[0], life=torque[1]),
            max_disconnected_torque=0.0,
            paired_lives=160,
            oracle_lives=48,
            screen_lives=sum(
                int(fresh["screen" + str(f)].size // 3) for f in oracle_fields
            ),
            finalist_lives=sum(
                int(fresh["score" + str(f)].size // 3) for f in oracle_fields
            ),
            calibration_lives=384,
            replay_bytes_match=True,
            source_hashes=True,
            read_only_learning_writes=0,
            read_only_probe_energy=0,
            initial_W_nonzero=0,
            initial_Wbal_nonzero=0,
            checks=[
                "no policy weights",
                "no explicit inverse or solve",
                "no morphology or channel ID rule",
                "no binary control gate",
                "identical pre-intervention prefixes",
                "per-substep assertion",
                "full search and calibration replay",
                "per-tick SHA-256 and per-second records",
                "independent endpoint and paired counts",
            ],
        )
        if first:
            stats.dump("audit.json", dict(**result, unit=u, max_case_p99_ms=clock))
        else:
            old = json.loads((R / "audit.json").read_text())
            assert all(old[k] == v for k, v in result.items())
            assert all(
                old["unit"][k] == v for k, v in u.items() if k != "synthetic_p99_ms"
            )
            assert max(old["max_case_p99_ms"].values()) < 0.2
            check("checksums")
        print(result, clock, "bytes", size(), flush=True)
        return result["exit_code"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertion checks required")
    sys.exit(verify(sys.argv[1:] == ["--initial-audit"]))
