"""Standalone diagnostic audit. Failures raise (1), a valid Dev stop returns 2."""

from sim import *
from dev import names
from analysis_tools import *
from physics import check
import subprocess, re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

if not __debug__:
    raise RuntimeError("Audit requires assertions")


def records(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def hard_boundary():
    for file in [
        "base.py",
        "sim.py",
        "dev.py",
        "breed.py",
        "breed_b.py",
        "breed_c.py",
        "tune.py",
        "config_c.py",
        "config_d.py",
        "core.cpp",
        "core_b.cpp",
        "core_c.cpp",
    ]:
        src = Path(file).read_text()
        assert not re.search(
            r"healthy_basis|common\.py|\bsynergy_stream\b|\.backward\s*\(|autograd|ReplayBuffer|\bGate\b|%\s*35|\.svd\(|0\.017|0\.105",
            src,
        ), file
        if file.endswith(".cpp"):
            assert not re.search(r"fopen|fstream|\bopen\b|system\(|dlopen|popen", src)
            brain = src.split("struct Brain")[1].split("inline double dist")[0]
            assert not re.search(
                r"\b(seed|dead|mask|onset|goal|mjData|mjModel|qfrc_actuator|stage|out)\b|%",
                brain,
            )
            assert "j < 38" in brain and "noise[i]" in brain
    assert not any(k in sys.modules for k in ["common", "synergy_stream", "quad_env"])
    # Exercise the installed Python audit hook on synthetic open events. No file reads.
    for name in ["common.py", "synergy_stream.py", "raw/healthy_basis.npz"]:
        try:
            sys.audit("open", str(QUAD.parent / name), "r", 0)
        except PermissionError:
            continue
        raise AssertionError(name)
    subprocess.run(["bash", "build.sh", "--check"], check=True)


def symmetry(g):
    assert g.dtype == np.float32 and g.shape == (81,) and g.nbytes < 1024

    def k(x, y, z):
        return lib.kernel(g.ctypes.data, x, y, z)

    residue = 0
    for a, b, c in np.random.default_rng(1).normal(size=(8192, 3)).tolist():
        v = k(a, b, c)
        assert np.isfinite(v)
        residue = max(residue, abs(k(-a, -b, c) + v), abs(k(a, 0, c)), abs(k(a, b, 0)))
    assert residue < 1e-6 and abs(k(1, 1, 1)) > 0
    return residue


def rescore(r):
    times = min(3, r["lag"] / 200)
    return (
        0.68 * r["pure"]
        + 0.24 * r["noisy"]
        + 2 * r["pcap"]
        - 200 * r["updates"]
        - 36 * r["storm"]
        - 20 * times
        + 0.06 * r["restore"]
        - 100 * r["fallen"]
    )


def selection(a, weights):
    z = np.asarray([rescore(x) for x in a["stats"]]).reshape(-1, len(weights)) @ weights
    np.testing.assert_allclose(z, a["scores"], atol=5e-5, rtol=1e-6)
    assert a["winner"] == int(np.argmax(z))
    return z


def lineage():
    jobs = []
    count = 0
    curves = {}
    for run, k, pop in [("b", 18, 32), ("c", 16, 28), ("d", 20, 32)]:
        lines = [json.loads(line) for line in open("raw/" + run + ".jsonl")]
        curve = records(f"results/evolution_{run}.csv")
        curves[run] = curve
        assert len(lines) == len(curve) == k + 1
        archive = []
        for j, (rec, row) in enumerate(zip(lines, curve)):
            assert "5080" in rec["device"] and rec["gen"] == int(row["gen"]) == j
            n = 4 if run == "b" else 6
            assert rec["seeds"] == [(5 * j + i) % 12 + 1 for i in range(0, 12, 12 // n)]
            assert rec["fault"] == [[1, 3]] * (n - 2) + [
                [[1, 7], [3, 5]][j % 2],
                [[1], [3], [5], [7]][j % 4],
            ]
            score = selection(
                rec, [0.35, 0.35, 0.15, 0.15] if n == 4 else [0.21] * 4 + [0.08] * 2
            )
            assert len(score) == len(rec["pop"]) == pop
            count += len(rec["stats"]) + 4
            assert (
                abs(float(row["mean_fitness"]) - score.mean()) < 1e-4
                and abs(float(row["best_fitness"]) - score.max()) < 1e-4
            )
            genes = np.asarray(rec["pop"], "f")
            if j == 0:
                assert np.array_equal(np.load(f"raw/random_{run}.npz")["dna"], genes[0])
            else:
                assert np.array_equal(genes[: len(elite)], elite)
            elite = genes[np.argsort(-np.array(rec["scores"]))[: pop // 4]]
            winner = genes[rec["winner"]]
            archive.append(winner)
            if run == "d" and j == k:
                finals = json.load(open("raw/finals.json"))
                assert np.array_equal(
                    np.unique(np.vstack([elite, *archive]), axis=0), finals["finals"]
                )
                assert finals["games"] == [[i, [1, 3]] for i in range(1, 13)] + [
                    [1, [1, 7]],
                    [4, [3, 5]],
                    [7, [3]],
                    [10, [5]],
                ]
                selection(finals, [0.07] * 12 + [0.04] * 4)
                count += len(finals["stats"])
                winner = np.asarray(finals["finals"][finals["winner"]], "f")
                for m, (s, f) in enumerate(finals["games"]):
                    jobs.append(
                        (winner, s, f, finals["stats"][16 * finals["winner"] + m])
                    )
            assert np.array_equal(np.load(f"raw/{run}{j}.npz")["dna"], winner)
            assert len(rec["valid"]) == 4
            for m, v in enumerate(rec["valid"]):
                jobs.append((winner, 13 + m, (1, 3), v))
            for key in rec["valid"][0]:
                assert np.isclose(
                    float(row["val_" + key]), np.mean([v[key] for v in rec["valid"]])
                )

    def verify_life(args):
        g, s, f, expected = args
        v = summary(life(g, s, f, train=True))
        for key in v:
            if key != "p99":
                assert v[key] == expected[key], (s, key, v[key], expected[key])

    with ThreadPoolExecutor(14) as pool:
        list(pool.map(verify_life, jobs))
    assert records("results/evolution.csv") == curves["d"]
    return count, len(jobs), curves["d"]


def dev_audit(g):
    random = np.load("raw/random_d.npz")["dna"]
    assert symmetry(random) < 1e-6
    rows = []
    jobs = []

    def one(pair):
        k, s = pair
        path = Path("raw") / ((("d20_" if k != 4 else "") + names[k]) + f"_{s}.npy")
        z = np.load(path)
        if k != 4:
            new = life(random if k == 2 else g, s, mode=[0, 1, 0, 2][k])
            assert np.array_equal(z[:, :9], new[:, :9]) and np.array_equal(
                z[:, 10:], new[:, 10:]
            )
            if k == 0:
                assert np.percentile(new[:, 9], 99) < 0.5
        assert not z[13500:15000, 4].any() and not z[13500:15000, 6].any()
        assert not z[:, 8].any()
        if k in (1, 3):
            assert not z[:, 4].any()
        if k == 0:
            frozen = np.load(f"raw/d20_{names[1]}_{s}.npy")
            first = np.flatnonzero(z[:, 4] > 0)
            n = int(first[0]) + 1 if len(first) else len(z)
            assert np.array_equal(z[:n, 11:], frozen[:n, 11:])
            assert not z[z[:, 3] == 0, 10].any()
            assert np.ptp(z[3000:13500, 6]) > 0 and np.ptp(z[3000:13500, 7]) > 0
        # Independent extraction from the time axis, using raw physical distances.
        before = np.vstack((np.zeros(2), z[:-1, 19:21]))
        v = (
            np.linalg.norm(z[:, 48:] - before, axis=1)
            - np.linalg.norm(z[:, 48:] - z[:, 19:21], axis=1)
        ) * 50000
        np.testing.assert_allclose(v, z[:, 0], atol=1e-8)
        sec = np.arange(len(z)) / 50 - 60

        def m(a, b, col=v):
            return col[(sec >= a) & (sec < b)]

        out = summary(z)
        for key, a, b in [
            ("healthy", -60, -30),
            ("initial", 0, 20),
            ("early", 30, 60),
            ("late", 180, 240),
            ("pure", 210, 240),
            ("noisy", 180, 210),
            ("restore", 240, 270),
        ]:
            assert abs(m(a, b).mean() - out[key]) < 1e-8
        assert (
            m(180, 240, z[:, 1]).sum() == out["cap"]
            and m(210, 240, z[:, 1]).sum() == out["pcap"]
        )
        return path, dict(arm=names[k], seed=s, **out)

    with ThreadPoolExecutor(12) as pool:
        for path, r in pool.map(
            one, [(k, s) for k in range(5) for s in range(101, 105)]
        ):
            rows.append(r)
            jobs.append((path, (1, 3)))
            if r["arm"] == names[0]:
                jobs.append((path, (5, 7)))
    return rows, jobs


def check_csv(file, rows):
    actual = records("results/" + file + ".csv")
    assert len(actual) == len(rows)
    for a, r in zip(actual, rows):
        assert a == {k: str(x) for k, x in r.items()}, (a, r)


def main():
    if "--record" not in sys.argv:
        for line in Path("checksums.sha256").read_text().splitlines():
            digest, p = line.split("  ", 1)
            assert Path(p).resolve().is_relative_to(ROOT) and sha(p) == digest, p
    hard_boundary()
    print("Boundary and native builds OK", flush=True)
    import torch

    calls = dict(backward=0, grad=0)

    def deny(key):
        def inner(*a, **kw):
            calls[key] += 1
            raise AssertionError(key)

        return inner

    torch.Tensor.backward = torch.autograd.backward = deny("backward")
    torch.autograd.grad = deny("grad")
    torch.set_grad_enabled(False)
    params()
    g = np.load("raw/stream_dna.npz")["dna"]
    assert np.array_equal(g, np.load("raw/d20.npz")["dna"])
    residual = symmetry(g)
    # Spawn clean processes for HandRef and the Python physics audit.
    ref = subprocess.Popen([sys.executable, "-B", "reference.py", "--verify"])
    rows, jobs = dev_audit(g)
    print("Deterministic Dev trajectories OK", flush=True)
    import multiprocessing as mp

    with ProcessPoolExecutor(9, mp_context=mp.get_context("spawn")) as pool:
        physical = pool.map(check, jobs)
        count, reruns, evo = lineage()
        report = list(physical)
    assert ref.wait() == 0
    check_csv("summary", rows)
    check_csv("contrasts", contrasts(rows))
    assert not records("results/unseen_rear_summary.csv")
    # Synthetic test vectors only. There are no formal p values at a Dev stop.
    assert exact(np.ones(16)) == (0.0, 2 / 65536) and exact(np.zeros(16)) == (1.0, 1.0)
    np.testing.assert_allclose(holm([0.05, 0.001, 0.2, 0.02]), [0.1, 0.004, 0.2, 0.06])
    gate = evaluate(rows, evo)
    assert any(not x["passed"] for x in gate.values()), (
        "Dev passed: lock before any formal run"
    )
    audit = dict(
        status="DEV_STOP",
        formal_lives=0,
        rear_performance_lives=0,
        dna_sha256=sha("raw/stream_dna.npz"),
        warm_sha256=sha(WARM),
        quad_sha256=sha(QUAD),
        bytes=g.nbytes,
        symmetry_residue=residual,
        backward=calls["backward"],
        autograd_grad=calls["grad"],
        B=1,
        all_search_lives=count,
        validation_and_finalist_reruns=reruns,
        dev_lives=len(rows),
        physical_checks=report,
        gate=gate,
        holm="synthetic self-check only",
    )
    audit["native_control_p99_ms"] = [r["p99"] for r in rows[:4]]
    audit["recovery"] = []
    for r in rows[:4]:
        z = np.load("raw/d20_" + r["arm"] + "_" + str(r["seed"]) + ".npy")
        recovery = z[15000:]
        silent = recovery[:, 3] == 0
        assert not recovery[silent, 10].any()
        assert not z[:3000, 4].any() and not z[:3000, 3].any()
        audit["recovery"].append(
            dict(
                seed=r["seed"],
                fallen=bool(r["fallen"]),
                lag_ms_or_censored=r["lag"],
                silent_probes=int(silent.sum()),
                different_actions=int(recovery[silent, 10].sum()),
                early_sigma=float(z[3000:4000, 6].mean()),
                late_sigma=float(z[12000:13500, 6].mean()),
                early_tau_steps=float(z[3000:4000, 7].mean()),
                late_tau_steps=float(z[12000:13500, 7].mean()),
            )
        )
    audit.update(
        hardware="RTX 5080 for evolution, Ryzen 9 9950X3D for physical lives",
        native_builds_matched=3,
        forbidden_file_tests=3,
        handref_separate_process=True,
        dev_pure_nonzero_updates=0,
        dev_pure_nonzero_sigma=0,
        dead_torque_abs_max=0,
        output_comparison="float32 byte equality at identical input after silencing",
    )
    if "--record" in sys.argv:
        Path("results/audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    else:
        assert audit == json.load(open("results/audit.json")) or json.loads(
            json.dumps(audit)
        ) == json.load(open("results/audit.json"))
    print(
        "Physical, lineage and statistical self-checks OK. DEV_STOP",
        [k for k, v in gate.items() if not v["passed"]],
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
