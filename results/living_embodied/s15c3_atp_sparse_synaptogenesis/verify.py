import sys

sys.dont_write_bytecode = True
import env
from pathlib import Path
import ctypes as ct
import csv, sys, subprocess, tempfile, traceback, json, math
import numpy as np
import train, exam, analysis
from train import ptr, check, R
from exam import dump, arms, fields


def mathematics(folder, arm, g):
    lib = ct.CDLL(str(folder) + "/probe.so")
    lib.sequence.restype = lib.posture.restype = lib.cells.restype = None
    rng = np.random.default_rng(150125)

    def forward(x, eps):
        steps, n = eps.shape
        u = np.empty_like(eps)
        mu = np.empty((steps, 8))
        bal = np.empty((steps, 5))
        lib.sequence(arm, n, steps, *map(ptr, [g, x, eps, u, mu, bal]))
        assert all(np.isfinite(v).all() for v in [u, mu, bal])
        return u, mu, bal

    worst = 0.0
    for it in range(48):
        n = (6, 8, 12)[it % 3]
        x = rng.normal(0, 0.18, (1200, 3 * n + 14)).astype("f")
        x[:, 3 * n] += 0.96
        angle = rng.uniform(-np.pi, np.pi, len(x))
        x[:, -3:-1] = np.stack([np.cos(angle), np.sin(angle)], 1)
        eps = rng.normal(size=(1200, n))
        p = rng.permutation(n)
        while (p == np.arange(n)).all():
            p = rng.permutation(n)
        y = x.copy()
        for off in (0, n, 2 * n):
            y[:, off : off + n] = x[:, off + p]
        base = forward(x, eps)[0]
        moved = forward(y, np.ascontiguousarray(eps[:, p]))[0]
        assert abs(base).max() > 1e-5
        worst = max(worst, float(abs(base[:, p] - moved).max()))
    assert worst < 1e-12, worst
    axes = {}
    for axis in (1, 2, 4, 5):
        vals = []
        for amount in (0, 0.125, -0.125):
            n = 8
            x = np.zeros((2, 3 * n + 14), "f")
            x[:, 3 * n] = x[:, 3 * n + 11] = 1
            x[1, 3 * n + axis] = amount
            u, mu, bal = forward(x, np.zeros((2, n)))
            assert not u.any()
            out = np.empty(n)
            lib.posture(arm, n, ptr(g), ptr(x[1]), ptr(out))
            birth_mu = forward(x[1:], np.zeros((1, n)))[1][0]
            vals.append([birth_mu, bal[1], out])
        axes[str(axis)] = {}
        for name, (zero, pos, neg) in zip(
            ("mu", "input", "isolated_action"), zip(*vals)
        ):
            odd = float(abs(pos - neg).max() / 2)
            even = float(abs(pos + neg - 2 * zero).max())
            assert odd > 1e-10 and even < 1e-12, (axis, odd, even)
            axes[str(axis)][name] = dict(odd=odd, even=even)
    # The initial mu path is measured at birth. The normalized input path
    # requires a preceding neutral observation. Check both signs separately.
    x = rng.normal(size=(100000, 9))
    x[:, 4:8] = rng.uniform(0, [2, 2, 0.25, 1], (len(x), 4))
    x[::2, 3] *= 0.001
    x[:, 8] *= 0.025
    x[::2, 8] *= 0.001
    if arm == 2:
        theta = 0.05 * np.exp(5 * np.tanh(0.5 * float(g[63])))
        x[:, 6] *= max(1.0, 12 * theta)

    def cells(z):
        out = np.empty((len(z), 5))
        lib.cells(arm, len(z), ptr(g), ptr(z), ptr(out))
        assert np.isfinite(out).all()
        return out

    pos = cells(x)
    if arm == 2:
        # Reconstruct the entire structural update without calling Gene.
        b = 2 * np.tanh(0.5 * g[60:].astype(float))
        gate = lambda x: 0.5 + 0.5 * math.tanh(x)
        rate = 0.004 + 0.045 * gate(b[0])
        decay = 0.35 + 1.3 * gate(b[1])
        comp = 0.2 + 3 * gate(b[2])
        width = 0.008 + 0.14 * gate(b[4] - 0.5)
        scale = 40 + 600 * gate(b[5] - 0.4)
        energy = (x[:, 3] * scale) ** 2 + (x[:, 8] * scale) ** 2
        sq = (2.7 * x[:, 0]) ** 2
        aff = x[:, 6] + rate * (
            energy / (1 + energy)
            + 0.125 * sq / (1 + sq)
            - (decay + comp * x[:, 7]) * x[:, 6]
        )
        m = np.clip((aff - theta) / width, 0, 1)
        assert np.allclose(pos[:, 3], aff, rtol=1e-13, atol=1e-14)
        assert np.allclose(pos[:, 4], m, rtol=1e-12, atol=1e-12)

    x[:, [0, 1, 2, 3, 8]] *= -1
    neg = cells(x)
    odd = float(abs(pos[:, :3] + neg[:, :3]).max())
    even = float(abs(pos[:, 3:] - neg[:, 3:]).max())
    x[:, [0, 1, 2, 3, 8]] = 0
    drift = float(abs(cells(x)[:, :3]).max())
    x[:, 6] = 0
    assert not cells(x)[:, : 5 if arm == 2 else 4].any()
    assert max(odd, even, drift) == 0.0 and (pos[:, :3].std(0) > 1e-10).all()
    if arm == 2:
        assert (
            np.all(pos[:, 3:] >= 0)
            and pos[:, 4].min() == 0
            and 0 < pos[:, 4].max() <= 1
        )
        assert np.any((pos[:, 4] > 0) & (pos[:, 4] < 1))
    else:
        assert (pos[:, 4] == 1).all()
    return dict(
        birth_active_per_channel=[21, 36, 0][arm],
        permutations=48,
        ticks=1200,
        max_action_error=worst,
        posture=axes,
        cell_trials=len(x),
        odd_error=odd,
        structural_even_error=even,
        zero_drift=drift,
    )


def score(c, n):
    h, s, a, p, r, ok, survive, live, passed, checks = c.T
    assert np.array_equal(passed, live * (p >= 40))
    base = (
        52 * ok
        + 58 * survive
        + 80 * live
        + 55 * passed
        + 48 * np.tanh(s / 100)
        + 65 * np.tanh(a / 100)
        + 110 * np.tanh(p / 85)
        + 27 * np.tanh(r / 100)
    )
    h = h.reshape(-1, 4, n)
    q = h[:, :3].mean((1, 2))
    cr = h[:, 3].mean(1)
    return (
        base.reshape(-1, 4 * n).mean(1)
        + 47.5 * (np.tanh(q / 115) + np.tanh(cr / 115))
        + 120 * np.tanh(np.minimum(q, cr) / 115)
    )


def validate_training(i, rep, rows):
    pg = train.PGPE(i, rep)
    with np.load(R / f"training{i}_{rep}.npz") as z:
        gs, cs, centers, scores, sd, secs = [
            z[k] for k in ["genes", "c", "centers", "scores", "sd", "secs"]
        ]
        assert cs.shape == (200, 128, 10) and gs.shape == (
            200,
            32,
            66 if i == 2 else 60,
        )
        assert len(rows) == 200 and np.isfinite(cs).all()
        assert np.all((cs[:, :, 6] >= 0) & (cs[:, :, 6] <= 1))
        assert np.all(cs[:, :, 7] <= cs[:, :, 5])
        assert np.array_equal(cs[:, :, 7], cs[:, :, 6] == 1)
        assert all(np.isfinite(a).all() for a in [gs, cs, centers, scores, sd])
        usages = z["usage"]
        assert usages.shape == (200, 128, 3)
        assert ((usages[:, :, :2] >= 0) & (usages[:, :, :2] <= 1)).all()
        assert (usages[:, :, 0] <= usages[:, :, 1] + 1e-13).all()
        for t, (r, g, c, y) in enumerate(zip(rows, gs, cs, scores)):
            sec = 180 if t < 100 else 330
            assert (
                int(r["arm_id"]) == i
                and int(r["rep"]) == rep
                and int(r["gen"]) == t
                and int(r["seconds"]) == secs[t] == sec
            )
            u = usages[t]
            cost = 45 * ((u[:, 0] + u[:, 1]) * 0.5).reshape(32, 4).mean(1)
            assert np.array_equal(g, pg.ask()) and np.array_equal(y, score(c, 1) - cost)
            pg.update(y)
            assert np.array_equal(pg.m.astype("f"), centers[t]) and np.array_equal(
                pg.sd, sd[t]
            )
            assert np.all(
                c[:, 9].reshape(-1, 4)
                == np.array([2, 2, 0, 2]) * 200 * min(240, sec - 60)
            )
            h = c[:, 0].reshape(-1, 4)
            expect = [
                y.mean(),
                y.max(),
                h[:, :3].mean(),
                h[:, 3].mean(),
                *c[:, :9].mean(0),
                c[:, 9].sum(),
                pg.sd.mean(),
                *u.mean(0),
                score(c, 1).mean(),
                45 * u[:, :2].mean(),
            ]
            assert np.array_equal(list(map(float, list(r.values())[5:])), expect)
        idx = np.rint(np.linspace(100, 199, 8)).astype(int)
        candidates = list(centers[idx])
        tags = [f"mean_{t}" for t in idx]
        for index in np.argsort(-scores[100:].ravel(), kind="stable"):
            t, k = 100 + index // 32, index % 32
            if all(not np.array_equal(gs[t, k], v) for v in candidates):
                candidates.append(gs[t, k])
                tags.append(f"draw_{t}_{k}")
            if len(tags) == 12:
                break
        assert np.array_equal(z["tags"], tags) and np.array_equal(
            z["candidates"], candidates
        )
        return np.array(candidates), tags, int(cs[:, :, 9].sum())


def selections(lib):
    world = train.streams(8217, 8)
    rows = analysis.table("evolution.csv")
    sel = analysis.table("selection.csv")
    assert len(sel) == 24 and len(rows) == 400
    result = {}
    for i, g in [(2, exam.genes()[2])]:
        a = "C_atp"
        groups = [
            validate_training(i, r, rows[r * 200 : (r + 1) * 200]) for r in range(2)
        ]
        cand = np.concatenate([t[0] for t in groups])
        tags = [f"rep{idx}_{name}" for idx, t in enumerate(groups) for name in t[1]]
        checks = sum(t[2] for t in groups)
        assert (
            g.dtype == np.float32 and g.nbytes == [240, 240, 264][i] and g.nbytes <= 512
        )
        raw = train.run(lib, world, train.final_jobs(24, i), cand, 330)[0]
        v = raw[:, :, 0] * 20
        up = np.minimum.accumulate(raw[:, :, 2], axis=1) > 0
        vals = [
            v[:, l:h].mean(1)
            for l, h in [(10, 30), (30, 60), (60, 270), (270, 300), (300, 330)]
        ]
        c = np.column_stack(
            [
                *vals,
                up[:, 59],
                up.mean(1),
                up[:, -1],
                up[:, -1] & (vals[3] >= 40),
                raw[:, :, 4].sum(1),
            ]
        )
        assert np.array_equal(
            c[:, 9].reshape(24, 4, 8),
            np.broadcast_to(
                np.array([2, 2, 0, 2])[None, :, None] * 200 * 240, (24, 4, 8)
            ),
        )
        channels = np.tile(np.repeat([8, 8, 8, 6], 8), 24)
        base = score(c, 8)
        capacity = channels * 36 * 16500
        # Match the per-second accumulation order for exact archival reproduction.
        summed = np.zeros(len(raw))
        for second in range(330):
            summed += raw[:, second, 9]
        m = summed / capacity
        active = raw[:, :, 10].sum(axis=1) / capacity
        u = np.column_stack([m, active, raw[:, 269, 11] / channels])
        assert np.allclose(
            m, raw[:, :, 9].mean(axis=1) / (channels * 36 * 50), rtol=1e-14, atol=1e-15
        )
        assert ((u[:, :2] >= 0) & (u[:, :2] <= 1)).all()
        scores = base - 45.0 * ((m + active) / 2).reshape(24, 32).mean(1)
        assert np.allclose(
            scores,
            base - 22.5 * (m.reshape(24, 32).mean(1) + active.reshape(24, 32).mean(1)),
            atol=1e-12,
            rtol=0,
        )
        best = int(scores.argmax())
        assert np.array_equal(cand[best], g)
        assert (
            f"{a} 取 {tags[best]}，得分 {scores[best]:.12f}，净载荷 {g.nbytes} B"
            in Path("LOCK.md").read_text()
        )
        with np.load(R / f"selection{a}.npz") as z:
            assert (
                np.array_equal(z["c"], c)
                and np.array_equal(z["usage"], u)
                and np.array_equal(z["scores"], scores)
                and z["best"] == best
            )
        for j, r in enumerate(sel):
            assert r["arm"] == a and r["candidate"] == tags[j]
            d = c.reshape(24, 4, 8, 10)[j]
            assert np.array_equal(
                list(map(float, list(r.values())[2:])),
                [
                    scores[j],
                    *d[[0, 3], :, 0].mean(1),
                    int(j == best),
                    d[:, :, 7].sum(),
                    d[:, :, 8].sum(),
                    d[:, :, 3].mean(),
                    base[j],
                    base[j] - scores[j],
                    *u.reshape(24, 32, 3)[j].mean(0),
                ],
            )
        result[a] = dict(
            net_bytes=g.nbytes,
            train_lives=51200,
            selection_replayed=768,
            candidate=tags[best],
            score=scores[best],
            training_torque_checks=checks,
            selection_torque_checks=int(c[:, 9].sum()),
        )
    return result


def independent_stats():
    # Alternative signed-rank null via polynomial coefficient counts.
    from collections import Counter
    from scipy.stats import rankdata

    def discrete(d, rank):
        nz = d[d != 0]
        weights = (rankdata(abs(nz)) * 2 if rank else abs(nz)).astype(int)
        counts = [1]
        for k, m in Counter(weights).items():
            buf = [0] * (len(counts) + m * k)
            for j in range(m + 1):
                coeff = math.comb(m, j)
                for z, u in enumerate(counts):
                    buf[j * k + z] += coeff * u
            counts = buf
        obs = abs(sum(weights * np.sign(nz)))
        return sum(
            v for k, v in enumerate(counts) if abs(2 * k - len(counts) + 1) >= obs
        ) / 2 ** len(nz)

    rows = analysis.table("paired_holm.csv")
    data = analysis.load()
    assert (
        len(rows)
        == len(set((r["left"], r["right"], r["endpoint"], r["test"]) for r in rows))
        == 112
    )
    raw = []
    for r in rows:
        f = r["endpoint"]
        l, x = data[r["left"]][f]
        q, y = data[r["right"]][f]
        p = discrete(x - y, True) if r["test"] == "Wilcoxon" else discrete(l - q, False)
        assert math.isclose(p, float(r["p"]), rel_tol=1e-12)
        raw.append(p)
    for r, p in zip(rows, raw):
        adjusted = min(1.0, max(x * sum(y >= x for y in raw) for x in raw if x <= p))
        assert math.isclose(adjusted, float(r["holm"]), rel_tol=1e-12) and int(
            r["reject"]
        ) == (adjusted <= 0.05)
    assert set((r["left"], r["right"]) for r in rows) == set(analysis.pairs)
    for left, right in analysis.pairs:
        assert set(
            (r["endpoint"], r["test"])
            for r in rows
            if (r["left"], r["right"]) == (left, right)
        ) == {
            (endpoint, test)
            for endpoint in data[left]
            for test in (
                "Wilcoxon",
                "McNemar" if endpoint != "cluster" else "cluster_sign",
            )
        }
    return len(rows)


def replay(lib):
    tim = []
    total = 0
    for dev in [True, False]:
        rec, times, struct, starts, masks = exam.suite(lib, dev)
        prefix = "dev" if dev else "blind"
        for path, s in exam.split(rec, dev).items():
            assert (R / path).read_text() == s, path
        with np.load(R / (prefix + "_structural.npz")) as z:
            assert set(z.files) == set(struct)
            for k in z.files:
                assert np.array_equal(z[k], struct[k])
        with np.load(R / (prefix + "_sensors.npz")) as z:
            assert set(z.files) == set(starts) | set(masks)
            for k, x in {**starts, **masks}.items():
                assert np.array_equal(z[k], x)
        original = analysis.table(prefix + "_timing.csv")
        assert len(original) == len(times)
        for r, t in zip(original, times):
            assert all(
                str(t[k]) == r[k] for k in ["arm", "field", "seed", "active_ticks"]
            )
            assert int(r["active_ticks"]) == (19500 if r["field"] == "ABA" else 12000)
            assert all(0 < float(r[k]) < 0.2 for k in ("p99_ms", "active_p99_ms"))
        tim.extend(original)
        total += sum(r["checks"] for r in rec)
        print(
            prefix,
            "native reproduction",
            len(rec),
            "max p99 ms",
            max(r["p99_ms"] for r in times),
            flush=True,
        )
    return dict(
        dev_replayed=96,
        historical_replayed_exact=672,
        blind_replayed=1120,
        exam_torque_checks=total,
        max_abs_disconnected_torque=0.0,
        max_p99_ms=max(float(r["p99_ms"]) for r in tim),
        max_active_p99_ms=max(float(r["active_p99_ms"]) for r in tim),
        p99_ms_by_arm={
            a: max(float(r["p99_ms"]) for r in tim if r["arm"] == a) for a in arms
        },
    )


def startup():
    info = {}
    for split, first, num, ns in [
        ("dev", 8001, 8, (6, 8)),
        ("blind", 8101, 32, (6, 8, 12)),
    ]:
        with np.load(R / f"{split}_sensors.npz") as sensors:
            for a in ["C-ATP"] if split == "dev" else ["B-AGC", "C-NoATP", "C-ATP"]:
                for n in ns:
                    ms = np.stack(
                        [sensors[f"{a}_{n}_{s}"] for s in range(first, first + num)]
                    )
                    assert ms.shape == (num, 2, 36)
                    root = np.sqrt(np.sum(ms, axis=0) / num)
                    ratios = root.max(1) / root[:, :16].mean(1)
                    individual = np.sqrt(ms[:, 1, :])
                    per = individual.max(1) / individual[:, :16].mean(1)
                    key = f"{split}_{a}_{n}"
                    info[key] = dict(
                        raw_ratio=ratios[0],
                        ratio=ratios[1],
                        worst_seed_ratio=per.max(),
                        median_seed_ratio=np.median(per),
                        seeds_above_or_equal_3=int((per >= 3).sum()),
                        rhythm_mean=root[1, :16].mean(),
                        maximum=root[1].max(),
                        argmax=int(root[1].argmax()),
                    )
                    assert ratios[1] < 3, (key, info[key])
    return info


def provenance():
    import ast

    for file in ("infant.hpp", "world.hpp", "probe.cpp", "synthetic.cpp"):
        assert Path(file).read_bytes() == (exam.C2 / file).read_bytes()

    def code(p):
        return {
            node.name: ast.dump(node)
            for node in ast.parse(p.read_text()).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        }

    before, after = code(exam.C2 / "train.py"), code(Path("train.py"))
    for name in [
        "PGPE",
        "components",
        "fitness",
        "balanced",
        "train_jobs",
        "streams",
        "selection",
        "final_jobs",
        "run",
    ]:
        assert before[name] == after[name]
    assert code(exam.C2 / "exam.py")["weather"] == code(Path("exam.py"))["weather"]
    orig = (exam.C2 / "main.cpp").read_text()
    current = Path("main.cpp").read_text()
    current = (
        current[: current.index("        double gate_sum=")]
        + current[current.index("        if (sha)\n          ms") :]
    )
    current = current.replace("  assert(omp_get_max_threads()==32);\n", "").replace(
        "&& arm == 2);", "&& arm >= 0 && arm <= 2);"
    )
    assert orig == current
    for sec in (180, 330):
        for m, p in [(0, 0), (1, 1), (0.25, 0.5)]:
            raw = np.zeros((4, sec, 24))
            for j, n in enumerate([8, 8, 8, 6]):
                raw[j, :, 9:12] = [m * 50 * 36 * n, p * 50 * 36 * n, p * 36 * n]
            u = train.usage(raw, 1)
            assert np.all(u == [m, p, p * 36]) and train.charge(
                np.zeros((4, 10)), u, 1
            )[0] == -22.5 * (m + p)


def verify(create=False):
    if not create:
        check("checksums")
    exam.guard()
    provenance()
    for name in ["dev", "blind_input", "blind"]:
        check(name)
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "synthetic.cpp",
                "-o",
                folder + "/synth",
            ],
            check=True,
        )
        assert (
            subprocess.check_output([folder + "/synth"])
            == (R / "synthetic.txt").read_bytes()
        )
        lib = exam.build(folder)
        math_tests = {
            a: mathematics(folder, min(i, 2), g)
            for i, (a, g) in enumerate(
                zip(arms[:4], exam.genes(True) + [exam.genes()[2]])
            )
        }
        print("Mathematics passed", flush=True)
        winners = selections(train.library(folder + "/train.so"))
        print("Selection passed", flush=True)
        physical = replay(lib)
    for path, content in analysis.outputs().items():
        assert (R / path).read_text() == content, path
    import mechanism

    diagnostic = mechanism.diagnose()
    if create:
        with (R / "mechanism.json").open("x") as f:
            f.write(diagnostic)
    else:
        assert (R / "mechanism.json").read_text() == diagnostic
    audit = dict(
        engineering="PASS",
        c2_headers_byte_equal=True,
        c2_rng_and_pgpe_equal=True,
        physics="double",
        threads=32,
        lambda_atp=45.0,
        family_alpha=0.05,
        mujoco="4.2.0",
        math=math_tests,
        startup=startup(),
        selection=winners,
        **physical,
        holm_tests=independent_stats(),
    )
    audit["total_disconnected_checks"] = physical["exam_torque_checks"] + sum(
        v["training_torque_checks"] + v["selection_torque_checks"]
        for v in winners.values()
    )
    if create:
        with (R / "audit.json").open("x") as f:
            f.write(dump(audit))
    else:
        assert (R / "audit.json").read_text() == dump(audit)
        check("checksums")
    if not create:
        expected = {
            str(f)
            for f in Path(".").rglob("*")
            if f.is_file() and f.parts[0] != "tmp" and f.name != "checksums.sha256"
        }
        assert expected == {
            line.split("  ", 1)[1]
            for line in Path("checksums.sha256").read_text().splitlines()
        }
    size = sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file())
    assert size < 20000000
    print("PASS", size, "bytes", flush=True)


if __name__ == "__main__":
    # Map even a native assertion failure in the replay worker to exit status 1.
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.argv[1:2] != ["--worker"]:
        code = subprocess.call(
            [sys.executable, "-B", __file__, "--worker", *sys.argv[1:]]
        )
        sys.exit(0 if code == 0 else 1)
    try:
        assert sys.argv[2:] in ([], ["--record"])
        verify(len(sys.argv) == 3)
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
