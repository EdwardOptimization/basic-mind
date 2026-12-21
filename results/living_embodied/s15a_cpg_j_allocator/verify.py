#!/usr/bin/env python3
"""Return 2 only for a fully verified development stop. Other errors fail."""

import os, sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
Path("tmp").mkdir(exist_ok=True)
v = Path("../../../.venvs/gpu_physics").resolve()
if Path(sys.prefix) != v or not sys.flags.dont_write_bytecode:
    os.execv(
        str(v / "bin/python"), [str(v / "bin/python"), "-B", "verify.py", *sys.argv[1:]]
    )
if not __debug__:
    raise RuntimeError("Assertions required")
os.environ.update(
    TMPDIR=str(Path("tmp").absolute()), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="28"
)
import csv, math, subprocess, json, ctypes as ct, tempfile, numpy as np

R = Path("results")


def read(name):
    return list(csv.DictReader((R / name).open()))


def check(name):
    subprocess.run(["sha256sum", "--quiet", "-c", name + ".sha256"], check=True)


def ptr(x):
    return ct.c_void_p(x.ctypes.data)


def symmetry(lib):
    rng = np.random.default_rng(40212)
    worst = 0.0
    cases = 0
    for n in (6, 7, 8, 9):
        for arm in range(4):
            x = rng.normal(0, 0.16, (16500, 3 * n + 14)).astype("f")
            x[:, 3 * n] = 0.995
            order = rng.permutation(n).astype("i")

            def forward(x, probe):
                u = np.empty((len(x), n), "f")
                lib.sequence(n, len(x), arm, ptr(probe), ptr(x), ptr(u))
                assert np.isfinite(u).all() and np.abs(u[3000:]).max() > 0.1
                return u

            base = forward(x, order)
            for _ in range(3):
                perm = rng.permutation(n)
                y = x.copy()
                for off in (0, n, 2 * n):
                    y[:, off + perm] = x[:, off : off + n]
                z = forward(y, perm[order].astype("i"))
                worst = max(worst, float(abs(base - z[:, perm]).max()))
                cases += 1
    assert worst < 1e-12
    return cases, worst


def replay(z):
    # Recreate streams independently in model-major order, recompile in this folder.
    jobs = z["tasks"]
    out = np.zeros_like(z["raw"])
    mat = np.zeros((len(jobs), len(z["times"]), 98))
    m = np.zeros((len(jobs), 4))
    weather = np.zeros((16, 16500, 41))
    targets = np.zeros((16, 2048, 2))
    for i in range(16):
        s = 8001 + i % 8
        d = (38, 32)[i // 8]
        g = np.random.default_rng(s + 20000)
        weather[i, :, :d] = g.standard_normal((16500, d)) * 0.0005
        weather[i, :, d : d + 3] = g.standard_normal((16500, 3)) * 0.2
        weather[i, 1500:3000] *= 10
        a, r = (
            np.random.default_rng(s).uniform([-np.pi, 0.6], [np.pi, 1.0], (2048, 2)).T
        )
        targets[i, :, 0] = r * np.cos(a)
        targets[i, :, 1] = r * np.sin(a)
    times = z["times"]
    with tempfile.TemporaryDirectory(dir="tmp") as td:
        so = td + "/replay.so"
        subprocess.run(["bash", "build.sh", so], check=True)
        lib = ct.CDLL(so)
        lib.init()
        cases, err = symmetry(lib)
        lib.evaluate(
            len(jobs),
            *[ptr(x) for x in (jobs, weather, targets, out, mat, times)],
            len(times),
            ptr(m),
        )
        assert (
            np.array_equal(out, z["raw"])
            and np.array_equal(mat[:40], z["diag"])
            and np.array_equal(m[:, :2], z["stats"][:, :2])
        )
        assert np.max(m[:, 2:]) < 0.2
    return cases, err


def rank_p(delta):
    # Integer doubled midranks and a subset-sum distribution.
    d = [float(v) for v in delta if v != 0]
    a = list(map(abs, d))
    dist = {0: 1}
    obs = 0
    for v in d:
        rank = 1 + 2 * sum(q < abs(v) for q in a) + a.count(abs(v))
        obs += rank * (1 if v > 0 else -1)
        nxt = {}
        for k, c in dist.items():
            for j in [k + rank, k - rank]:
                nxt[j] = nxt.get(j, 0) + c
        dist = nxt
    return sum(c for k, c in dist.items() if abs(k) >= abs(obs)) / 2 ** len(d)


def audit():
    for name in ("initial", "inputs", "dev"):
        check(name)
    assert not Path("LOCK.md").exists()
    z = np.load(R / "dev.npz")
    x = z["raw"]
    m = z["stats"]
    summ = json.loads((R / "summary.json").read_text())
    labels = ["S15-Full", "S15-FrozenJ", "S15-ShuffledJ", "S15-NoMacro"]
    fields = ["front", "rear", "gain", "mask40", "mask32"]
    jobs = np.array(
        [(s, j, k) for k in range(4) for j in range(5) for s in range(8001, 8009)], "i"
    )
    assert np.array_equal(jobs, z["tasks"]) and x.shape == (160, 330, 15)
    assert not summ["blind_opened"] and summ["phase"] == "dev"
    assert (
        np.isfinite(x).all()
        and (m[:, 0] == 0).all()
        and np.max(m[:, 1]) < 1e-6
        and 0 < m[:, 2:].min() <= m[:, 2:].max() < 0.2
    )
    assert (
        not x[:, 270:300, 5:8].any()
        and not x[40:80, 60:, 5].any()
        and not x[120:, :, 6].any()
    )
    assert np.array_equal(x[:40, :60], x[40:80, :60])
    assert np.all(x[:40, 60:270, 5:8].sum(1) > 0)
    assert np.all(x[:40, 300:, 5:8].sum(1) > 0)
    v = x[:, 270:300, 0].sum(1) / 1.5
    ok = (x[:, :, 2].min(1) > 0) & (v >= 40)
    lines = read("per_seed.csv")
    assert len(lines) == 160
    for i, (s, j, k) in enumerate(jobs):
        mask = [10, 160, 0, 40, 32][j]
        e = np.zeros(330)
        e[60:300] = 200 * mask.bit_count()
        assert np.array_equal(x[i, :, 4], e)
        a = lines[i]
        assert (int(a["seed"]), a["test"], a["arm"], int(a["mask"])) == (
            s,
            fields[j],
            labels[k],
            mask,
        )
        assert (
            int(a["ok"]) == int(ok[i])
            and abs(float(a["pure"]) - v[i]) < 1e-10
            and int(a["checks"]) == e.sum()
        )
        assert int(a["with_capture"]) == int(ok[i] and x[i, 270:300, 1].sum() > 0)
        assert float(a["torque"]) == 0 and float(a["p99_ms"]) == m[i, 2]
    for idx in (0, 24):
        for i in range(idx + 8, 24 if idx == 0 else 40, 8):
            assert np.array_equal(x[idx : idx + 8, :60], x[i : i + 8, :60])
    pre = (x[:40, :60, 2].min(1) > 0).reshape(5, 8)[[0, 3]].sum(1)
    health = x[:40, 10:30, 0].sum(1).reshape(5, 8)[[0, 3]].mean(1)
    assert (
        np.allclose(health, summ["health_mm_s"]) and pre.tolist() == summ["pre_upright"]
    )
    ok = ok.reshape(4, 5, 8)
    v = v.reshape(4, 5, 8)
    tot = ok[:, :4].sum((1, 2))
    ci_ids = np.random.default_rng(454).integers(0, 8, (50000, 8))
    for k, label in enumerate(labels):
        info = summ["arms"][label]
        assert info["success"] == tot[k]
        assert np.allclose(
            np.percentile(ok[k, :4].sum(0)[ci_ids].sum(1) / 32, [2.5, 97.5]),
            info["cluster95"],
        )
        for j, f in enumerate(fields):
            row = info["tests"][f]
            h = ok[k, j].sum()
            assert h == row["ok"] and abs(v[k, j].mean() - row["pure"]) < 1e-10
            u = 1.959963984540054**2
            assert np.allclose(
                sorted(np.roots([64 + 8 * u, -16 * h - 8 * u, h * h])), row["wilson95"]
            )
    pairs = read("paired.csv")
    assert len(pairs) == 24
    values = []
    for r in pairs:
        k = labels.index(r["control"])
        j = fields.index(r["test"])
        diff = ok[0, j].astype(int) - ok[k, j]
        w = int(sum(diff == 1))
        l = int(sum(diff == -1))
        n = w + l
        assert (w, l) == (int(r["wins"]), int(r["losses"]))
        p = (
            min(1, 2 * sum(math.comb(n, b) for b in range(min(w, l) + 1)) / 2**n)
            if r["metric"] == "McNemar"
            else rank_p(v[0, j] - v[k, j])
        )
        assert abs(p - float(r["p"])) < 1e-12
        values.append(p)
    order = np.argsort(values)
    adj = np.minimum(1, np.maximum.accumulate(np.sort(values) * np.arange(24, 0, -1)))
    assert (
        np.allclose(adj, [float(pairs[k]["holm"]) for k in order])
        and adj[0] == summ["min_holm"]
    )
    d = read("diagnostics.csv")
    assert len(d) == 40 * len(z["times"])
    for i, (r, vec) in enumerate(zip(d, z["diag"].reshape(-1, 98))):
        j = fields.index(r["test"])
        t = int(r["sec"])
        assert t * 50 == z["times"][i % len(z["times"])]
        A, B = vec[:96].reshape(2, 8, 6)
        n = 8 if j < 3 else 6
        group = [h for h in range(n) if [10, 160, 170, 40, 32][j] >> h & 1]
        norms = [math.sqrt(sum(q * q for q in col)) for col in A[:n]]
        ratio = np.mean([norms[h] for h in group]) / np.mean(
            [val for h, val in enumerate(norms) if h not in group]
        )
        assert abs(float(r["ratio"]) - ratio) < 1e-10
        if 60 <= t < 300:
            for h in range(8):
                if [10, 160, 0, 40, 32][j] >> h & 1:
                    assert not B[h].any()
        assert (
            abs(
                float(r["cos"])
                - np.dot(A.ravel(), B.ravel()) / (np.linalg.norm(A) * np.linalg.norm(B))
            )
            < 1e-10
        )
        for key, J in [("D", A), ("D_fd", B)]:
            assert (
                abs(
                    float(r[key])
                    - 0.5
                    * np.log2(1 + 100 * np.linalg.svd(J, compute_uv=False) ** 2).sum()
                )
                < 1e-10
            )
    cases, err = replay(z)
    gates = dict(
        health=bool(min(health) >= 80 and min(pre) >= 7),
        absolute=bool(tot[0] >= 20),
        vs_frozen=bool(tot[0] - tot[1] >= 4),
        vs_shuffle=bool(tot[0] - tot[2] >= 4),
    )
    assert (
        gates == summ["gate1_science"]
        and not all(gates.values())
        and summ["release"] is False
    )
    return dict(
        engineering_pass=True,
        gate1_pass=False,
        exit_code=2,
        blind_opened=False,
        permutation_cases=cases,
        max_permutation_error=err,
        replayed_lives=len(jobs),
        bitwise_second_blocks=True,
        diagnostic_pairs=len(d),
        checks_main=int(x[:, :, 4].sum()),
        torque_max=float(m[:, 0].max()),
        clock_error_max=float(m[:, 1].max()),
        p99_max_ms=float(m[:, 2].max()),
        adaptive_p99_max_ms=float(m[:, 3].max()),
        pure_updates_and_probes=0,
        paired_tests=24,
        holm_min=float(adj.min()),
        core=tot.tolist(),
        gate1_science=gates,
    )


if __name__ == "__main__":
    check("checksums")
    files = {
        str(p)
        for p in Path(".").rglob("*")
        if p.is_file() and p.parts[0] != "tmp" and str(p) != "checksums.sha256"
    }
    assert files == {
        line.split("  ", 1)[1]
        for line in Path("checksums.sha256").read_text().splitlines()
    }
    assert sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file()) < 30000000
    a = audit()
    assert a == json.loads((R / "audit.json").read_text())
    print(
        "Audit PASS | Gate 1 STOP | Full, FrozenJ, ShuffledJ, NoMacro =",
        a["core"],
        "| exit 2",
    )
    sys.exit(2)
