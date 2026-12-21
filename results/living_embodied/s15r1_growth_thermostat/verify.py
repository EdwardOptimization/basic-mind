"""Run inside this directory, Python 3.12, NumPy, GCC and the fixed MuJoCo SDK."""

import os, sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
os.environ.update(
    TMPDIR=str(Path("tmp").resolve()), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="32"
)
Path("tmp").mkdir(exist_ok=True)
if not __debug__:
    raise RuntimeError("Assertions required")
from blind import *
from collections import Counter


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def match_table(name, rows):
    p = Path("tmp/cross.csv")
    try:
        table(p, rows)
        assert p.read_bytes() == Path("results/" + name + ".csv").read_bytes(), name
    finally:
        p.unlink(missing_ok=True)


def near(a, b, eps=2.0e-12):
    assert abs(float(a) - float(b)) < eps, (a, b)


def size():
    return sum(f.stat().st_size for f in Path(".").rglob("*") if f.is_file())


def rebuild(trace, arm, star, uk):
    # Start with z and the all-substep upright flag only.
    c = [(0.0, 0.0, 0.0)]
    q = [0.0]
    rho = vol = 0.0
    last = -1
    next_bout = bout = 0
    force = False
    u = k = err = 0.0
    for sec, (x, y, z, up, r, v, m, variance, front, idx, d) in enumerate(
        trace.tolist()
    ):
        assert up in (0, 1) and variance >= 0 and x * x + y * y + z * z <= 9 + 1e-12
        if sec == next_bout:
            frontier = not force and (bout % 5 == 0 if arm == 3 else rho > star)
            if not frontier:
                choice = (
                    len(c) - 1
                    if force
                    else min(
                        range(len(q)), key=lambda j: (q[j], (j - last - 1) % len(q))
                    )
                )
                last = choice
            force = False
            next_bout = sec + 6
            bout += 1
        assert front == int(frontier) and idx == (-1 if frontier else choice)
        drive = (
            1.0
            if arm == 3
            else min(1.5, 0.35 + 1.15 * (rho - star) / (1.05 - star))
            if frontier
            else 1 - q[choice]
        )
        dist = [
            (x - a) * (x - a) + (y - b) * (y - b) + (z - h) * (z - h) for a, b, h in c
        ]
        if not frontier:
            q[choice] = 0.6 * q[choice] + 0.4 * (
                math.exp(-dist[choice] / 0.245) if up else 0.0
            )
        if up and len(q) < 24 and min(dist) > 0.1225:
            c.append((x, y, z))
            q.append(0.0)
            centered = np.array(c) - np.mean(c, axis=0)
            mat = np.eye(3) + centered.T @ centered / (0.1225 * len(q))
            vol = sum(np.log2(np.diag(np.linalg.cholesky(mat))))
            if frontier:
                next_bout = sec + 1
                force = True
        # Explicit ordered addition avoids Python 3.12 compensated sums near a tie.
        rho = 0.0
        for mastery in q:
            rho += mastery
        rho /= len(q)
        assert len(q) == m
        err = max(err, abs(rho - r), abs(vol - v), abs(d - drive))
        if sec >= 165:
            k += rho * vol
        u += up
    near(u / 330 + (u == 330), uk[0])
    near(k / 165, uk[1])
    assert uk[2] == 0 and err < 1e-12, err
    return err


def trace_training(raw):
    rows = read("results/evolution.csv")
    curves = raw["curves"]
    assert (
        len(rows) == 1120
        and curves.shape == (140, 2, 4, 32, 4, 2)
        and np.isfinite(curves).all()
    )
    cal = json.load(open("raw/calibration.json"))
    T = cal["T"]
    L = max(120, min(330, round(90 * (2250 - T) / (69 * T))))
    assert L == cal["L"]
    for r in range(2):
        rg = rng(60000 + r)
        mu = np.tile(rg.normal(0, 0.35, 61), (4, 1))
        m = np.zeros_like(mu)
        v = m.copy()
        best = np.full(4, -np.inf)
        pool = np.zeros((4, 4, 61), "f")
        gens = np.zeros(4)
        for t in range(1, 141):
            z = rg.standard_normal((16, 61))
            z = np.vstack((z, -z))
            sd = 0.30 - 0.20 * (t - 1) / 139
            for a in range(4):
                row = rows[(t - 1) * 8 + 4 * r + a]
                assert (
                    int(row["gen"]),
                    row["arm"],
                    int(row["rep"]),
                    int(row["seed"]),
                    int(row["L"]),
                ) == (t, ARMS[a], r, 1000 + 500 * r + t, 90 if t < 3 else L)
                uk = curves[t - 1, r, a].mean(axis=1)
                fit = 2 * (uk[:, 0] + uk[:, 1])
                j = int(fit.argmax())
                for name, x in zip(
                    ["fitness", "best", "U", "K"], [fit.mean(), fit[j], *uk.mean(0)]
                ):
                    near(row[name], x)
                g = (mu[a] + sd * z[j]).astype("f")
                if a != 2:
                    g[-1] = 0
                if t >= 101 and fit[j] > best[a]:
                    best[a] = fit[j]
                    pool[a, 3] = g
                    gens[a] = t
                # Midranks by sorting, independent of the pairwise rank routine.
                lo = np.searchsorted(np.sort(fit), fit)
                hi = np.searchsorted(np.sort(fit), fit, side="right")
                grad = ((lo + hi - 1) / 62 - 0.5) @ z / 32
                m[a] = 0.9 * m[a] + 0.1 * grad
                v[a] = 0.999 * v[a] + 0.001 * grad**2
                mu[a] += (
                    0.06
                    * (m[a] / (1 - 0.9**t))
                    / (np.sqrt(v[a] / (1 - 0.999**t)) + 1e-8)
                )
                if a == 2:
                    near(row["best_star"], star(a, g))
                    near(row["mean_star"], star(a, mu[a].astype("f")))
                if t in (100, 120, 140):
                    pool[a, (t - 100) // 20] = mu[a]
        pool[[0, 1, 3], :, 60] = 0
        assert np.array_equal(pool, raw["pool"][:, r]) and np.array_equal(
            gens, raw["bg"][r]
        )
        assert np.array_equal(mu, raw["mu"][r])
    return curves[..., 0].size


def selection_check(lib, best, genes):
    raw = np.load("raw/training.npz")
    count = trace_training(raw)
    g = raw["pool"].reshape(32, 61)
    noise, wind = map(np.stack, zip(*(streams(s, 330) for s in range(8217, 8225))))
    uk = np.empty((8, 32, 4, 3))
    history = np.empty((8, 32, 4, 330, 11))
    lib.replay.restype = None
    lib.replay(*ptr(g, noise, wind, uk, history))
    assert np.array_equal(uk[..., :2], np.load("raw/validation.npy"))
    rows = read("results/selection.csv")
    assert len(rows) == 32
    scores = 2 * uk[..., :2].mean((0, 2)).sum(1)
    wins = []
    for i, row in enumerate(rows):
        a = i // 8
        r = i // 4 % 2
        assert row["arm"] == ARMS[a] and int(row["rep"]) == r
        assert (
            row["kind"]
            == ["mean100", "mean120", "mean140", "draw" + str(raw["bg"][r, a])][i % 4]
        )
        if a < 3:
            near(row["rho_star"], star(a, g[i]))
        near(row["score"], scores[i])
        for j, name in enumerate(["U", "K"]):
            near(row[name], uk[:, i, :, j].mean())
    for a in range(4):
        i = 8 * a + np.argmax(scores[8 * a : 8 * a + 8])
        assert np.array_equal(g[i], genes[a])
        wins.append(i)
    assert [i for i, row in enumerate(rows) if int(row["winner"])] == wins
    assert best == (1 if scores[wins[1]] >= scores[wins[2]] else 2)
    err = max(
        rebuild(history[s, i, f], i // 8, star(i // 8, g[i]), uk[s, i, f])
        for s, i, f in np.ndindex(8, 32, 4)
    )
    return count, err


def signed(delta):
    # Group equal magnitudes. Convolve binomial generating polynomials.
    counts = Counter(abs(x) for x in delta if x != 0)
    dist = np.array([1], dtype=np.int64)
    below = pos = 0
    for x, n in sorted(counts.items()):
        weight = 2 * below + n + 1
        below += n
        pos += weight * int(np.count_nonzero(delta == x))
        poly = np.zeros(n * weight + 1, np.int64)
        poly[::weight] = [math.comb(n, j) for j in range(n + 1)]
        dist = np.convolve(dist, poly)
    total = below * (below + 1)
    assert len(dist) == total + 1 and dist.sum() == 2**below
    p = min(1, 2 * min(dist[: pos + 1].sum(), dist[pos:].sum()) / 2**below)
    return below, pos / 2, (total - pos) / 2, p


def stats_check(data, best):
    x = data["logs"]
    rec = data["rec"]
    nav = data["nav"]
    cmd = np.repeat(np.eye(3), 2, axis=0) * np.tile([1, -1], 3)[:, None]
    vec = rec[..., :3]
    length = np.sqrt((vec**2).sum(-1))
    error = np.sqrt(((vec - cmd) ** 2).sum(-1))
    assert np.max(abs(error - rec[..., 5])) < 1e-13
    assert (
        np.max(abs((vec * cmd).sum(-1) / np.where(length > 0, length, 1) - rec[..., 4]))
        < 1e-13
    )
    assert np.array_equal(rec[..., 6], (rec[..., 3] > 0) & (error <= 0.45))
    assert np.array_equal(nav[..., 3], (nav[..., 2] > 0) & (nav[..., 0] >= 40))
    k = x[..., 4] * x[..., 5]

    def window(t, z):
        return z[:, :, :, t - 10 : t].mean((2, 3))

    v = x[..., 7]
    r = x[..., 4]
    vals = [
        k[:, :, :, 165:].mean(3).mean(2),
        k[:, :, :, 269].mean(2),
        window(10, v) / window(60, v),
        window(70, v) / window(60, v),
        window(60, r) - window(70, r),
        window(270, r) - window(70, r),
        window(270, k) - window(70, k),
        *[rec[..., i].mean((2, 3)) for i in [4, 5, 6]],
        *[nav[..., i].mean(2) for i in [0, 3, 1]],
    ]
    metrics = seed_metrics(**data)
    for xx, yy in zip(vals, metrics.values()):
        assert np.allclose(xx, yy, atol=1e-12, rtol=0)
    rows = read("results/paired_holm.csv")
    assert len(rows) == 78 and {(row["metric"], row["pair"]) for row in rows} == {
        (m, p)
        for m in metrics
        for p in ["B-A", "C-A", "B-D", "C-D", "C-B", ARMS[best] + "-E"]
    }
    ps = []
    for row in rows:
        i, j = (ARMS.index(s) for s in row["pair"].split("-"))
        delta = metrics[row["metric"]][:, i] - metrics[row["metric"]][:, j]
        n, wp, wm, p = signed(delta)
        ps.append(p)
        assert int(row["n"]) == 32 and n == int(row["nonzero"])
        for key, value in zip(
            ["Wplus", "Wminus", "p_exact", "mean_delta", "median_delta"],
            [wp, wm, p, delta.mean(), np.median(delta)],
        ):
            assert float(row[key]) == value
    order = np.argsort(ps)
    adjusted = np.minimum(
        1, np.maximum.accumulate(np.array(ps)[order] * np.arange(78, 0, -1))
    )
    for j, i in enumerate(order):
        assert (
            adjusted[j] == float(rows[i]["p_holm"])
            and str(bool(adjusted[j] <= 0.05)) == rows[i]["reject"]
        )
    s = summary(best, data, metrics, comparisons(metrics, best))
    assert s == json.load(open("results/summary.json"))
    return s["gates"]


def manifest():
    return sorted(
        str(p)
        for p in Path(".").rglob("*")
        if p.is_file() and p.parts[0] != "tmp" and str(p) != "checksums.sha256"
    )


def verify():
    assert Path("checksums.sha256").exists()
    check("checksums initial sources training frozen exam")
    assert (
        sorted(
            line.split("  ", 1)[1]
            for line in Path("checksums.sha256").read_text().splitlines()
        )
        == manifest()
    )
    info = json.load(open("raw/unsealed.json"))
    assert info["frozen"] == digest("frozen.sha256") and info["exam"] == digest(
        "exam.sha256"
    )
    assert info["utc"] > Path("LOCK.md").read_text().splitlines()[2]
    best, genes = unlock()
    print("Hashes and seal sequence verified", flush=True)
    for name in ("replay", "exam"):
        subprocess.run(["bash", "build.sh", name, name + "_verify"], check=True)
    lib = ct.CDLL("./tmp/exam_verify.so")
    tests = mathcheck(lib)
    latency = json.load(open("raw/latency.json"))
    assert (
        latency["math"] == tests
        and np.max(latency["ms_p99"]) == latency["max_ms"] < 0.2
    )
    count, err = selection_check(ct.CDLL("./tmp/replay_verify.so"), best, genes)
    assert count == 143360
    print(
        "Training candidates reconstructed, validation replay identical",
        err,
        flush=True,
    )
    data, tm = simulate(lib)
    assert tm.max() < 0.2
    with np.load("raw/blind.npz") as original:
        for name, x in data.items():
            assert np.array_equal(original[name], x), name
    for name, rows in exports(**data).items():
        match_table(name, rows)
    for s, a, f in np.ndindex(32, 5, 5):
        i = best if a == 4 else a
        err = max(
            err,
            rebuild(data["logs"][s, a, f], i, star(i, genes[i]), data["uk"][s, a, f]),
        )
    scientific = stats_check(data, best)
    audit = dict(
        engineering="PASS",
        training_lives=count,
        selection_lives=1024,
        blind_base_lives=1600,
        clones=1600,
        identical_second_lives=800,
        independent_atlas_lives=1824,
        atlas_max_error=float(err),
        max_disconnected_torque=0.0,
        math=tests,
        slowest_p99_ms=latency["max_ms"],
        holm_tests=78,
        scientific=scientific,
    )
    assert size() < 30000000
    print("Replay p99 max (ms)", tm.max(), "bytes", size(), flush=True)
    if "--record" in sys.argv:
        assert not Path("results/audit.json").exists()
        write("results/audit.json", audit)
    else:
        assert json.load(open("results/audit.json")) == audit
        check("checksums")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    try:
        verify()
    finally:
        for name in ("replay", "exam"):
            Path("tmp/" + name + "_verify.so").unlink(missing_ok=True)
