from pathlib import Path
import numpy as np, hashlib, csv, json, subprocess, ctypes as ct, sys

F = Path("../s15b2_formal_infant_streamdna")
E = Path("../e5_5_stage1_grand_showdown")
P = Path("raw/infant_streamdna.npz")
R = Path("results")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def history():
    for root, manifest, files in [
        (
            F,
            "checksums",
            [
                "infant.hpp",
                "main.cpp",
                "probe.cpp",
                "evolve.py",
                "verify.py",
                "results/training1.npz",
                "results/selection.npz",
                "results/selection.csv",
                "results/selection_per_seed.csv",
            ],
        ),
        (
            E,
            "checksums",
            ["native/" + x.name for x in Path("native").glob("*")]
            + ["results/exam.csv", "final_run.py", "final_exam.py"],
        ),
        (
            E,
            "transfer",
            [
                "results/transfer.json",
                "../e2_formal_three_arenas/raw/hex12.xml",
                "../e2_formal_three_arenas/raw/hex12.bin",
            ],
        ),
        (
            E,
            "inputs",
            ["../e5_1_2a_multislot_and_readout/raw/J18r1.npz"]
            + [
                "../e3_scale500k_multimorph/raw/" + p
                for p in [
                    "quad.xml",
                    "crawler.xml",
                    "net.bin",
                    "crawler.bin",
                    "evo_dna_500k.npz",
                ]
            ],
        ),
    ]:
        hashes = {
            str(Path(p)): h
            for h, p in (
                s.split()
                for s in (root / (manifest + ".sha256")).read_text().splitlines()
            )
        }
        for p in files:
            assert sha(root / p) == hashes[p], p
            if p in ("infant.hpp", "main.cpp", "probe.cpp") or p.startswith("native/"):
                assert sha(p) == hashes[p]
    assert json.loads((E / "results/transfer.json").read_text())["mask"] == 170
    t = np.load(F / "results/training1.npz")
    g = t["candidates"][list(t["tags"]).index("mean_142")]
    assert (
        g.dtype == "<f4"
        and g.shape == (60,)
        and g.tobytes() == t["centers"][142].tobytes()
    )
    assert (
        hashlib.sha256(g).hexdigest()
        == "01646d794e7f273ba135af4f4a7e0c787f8c32c2cbaa7d96b602569bdb740801"
    )
    rows = list(csv.DictReader((F / "results/selection.csv").open()))
    sel = np.load(F / "results/selection.npz")
    assert len(rows) == 24 and sel["best"] == -1 and sel["values"].argmax() == 15
    assert (
        max(rows, key=lambda r: float(r["score"])) == rows[15]
        and rows[15]["candidate"] == "rep1_mean_142"
    )
    return g


def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)


def streams(start, count):
    assert (start, count) in ((8217, 8),)
    x = np.zeros((count * 2, 16500, 49))
    goals = np.empty((count * 2, 2048, 2))
    for i in range(2 * count):
        n = 8 if i < count else 6
        s = start + i % count
        rng = np.random.default_rng(20000 + s)
        d = n * 3 + 14
        x[i, :, :d] = rng.normal(size=(16500, d)) * 0.0005
        x[i, :, d : d + 3] = rng.normal(size=(16500, 3)) * 0.2
        x[i, 1500:3000, :41] *= 10
        x[i, :, 41 : 41 + n] = np.random.default_rng(40000 + s).normal(size=(16500, n))
        a, l = np.random.default_rng(s).uniform([-np.pi, 0.6], [np.pi, 1], (2048, 2)).T
        goals[i] = np.stack([l * np.cos(a), l * np.sin(a)], 1)
    return x, goals


def run(lib, env, jobs, dna, seconds, detail=False):
    j = np.asarray(jobs, dtype="i", order="C")
    g = np.asarray(dna, dtype="<f4", order="C")
    assert j.shape == (len(j), 4) and g.shape == (len(g), G)
    assert (j >= 0).all() and (j[:, 1] < len(env[0])).all() and (j[:, 3] < len(g)).all()
    a = np.zeros((len(j), seconds, 24))
    h = np.zeros((len(j), 32), "u1")
    t = np.zeros(len(j))
    lib.evaluate(
        len(j),
        ptr(j),
        ptr(env[0]),
        ptr(env[1]),
        ptr(g),
        seconds,
        ptr(a),
        ptr(h) if detail else None,
        ptr(t) if detail else None,
    )
    assert np.isfinite(a).all() and not a[:, :, 8].any()
    return a, h, t


def components(a):
    read = 150 if a.shape[1] == 180 else 270
    v = a[:, :, 0] * 20
    up = np.logical_and.accumulate(a[:, :, 2] > 0, axis=1)
    H, S, A, P = [
        v[:, i:j].mean(1)
        for i, j in ((10, 30), (30, 60), (60, read), (read, read + 30))
    ]
    rec = v[:, 300:].mean(1) if read == 270 else np.zeros(len(v))
    return np.stack(
        [
            H,
            S,
            A,
            P,
            rec,
            up[:, 59],
            up.mean(1),
            up[:, -1],
            up[:, -1] & (P >= 40),
            a[:, :, 4].sum(1),
        ],
        axis=1,
    )


def fitness(c):
    h, s, a, p, r, ok, survive, live, passed, checks = c.T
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


def balanced(c, n):
    fields = c.reshape(-1, 4, n, 10)
    q = fields[:, :3, :, 0].mean((1, 2))
    cr = fields[:, 3, :, 0].mean(1)
    other = fitness(c).reshape(-1, 4 * n).mean(1)
    return (
        other
        + 47.5 * (np.tanh(q / 115) + np.tanh(cr / 115))
        + 120 * np.tanh(np.minimum(q, cr) / 115)
    )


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
    assert max(residual, drift) == 0 and (np.std(pos, 0) > 1e-10).all()
    return dict(
        permutations=48,
        ticks_per_permutation=1200,
        max_action_error=worst,
        posture=axes,
        odd_trials=len(x),
        max_odd_error=residual,
        max_zero_drift=drift,
    )


G = 60


def validation(folder):
    g = history()
    assert np.load(P)["g"].tobytes() == g.tobytes() and P.stat().st_size <= 512
    lib = ct.CDLL(folder + "/val.so")
    assert lib.init() == 4002000
    lib.evaluate.restype = None
    math = tests(lib, folder, g)
    jobs = [[f, s + 8 * (f == 3), 0, 0] for f in range(4) for s in range(8)]
    a, h, t = run(lib, streams(8217, 8), jobs, [g], 330, True)
    orig = [
        r
        for r in csv.DictReader((F / "results/selection_per_seed.csv").open())
        if r["candidate"] == "rep1_mean_142"
    ]
    assert [r["sha256"] for r in orig] == [v.tobytes().hex() for v in h]
    c = components(a)
    sel = np.load(F / "results/selection.npz")
    assert (
        np.array_equal(c, sel["c"].reshape(24, 32, 10)[15])
        and balanced(c, 8)[0] == sel["values"][15]
    )
    assert (t > 0).all() and t.max() < 0.2
    return dict(
        math=math,
        validation=dict(
            sha_matches=32,
            score=balanced(c, 8)[0],
            read=c[:, 3].mean(),
            success=int(c[:, 8].sum()),
            upright=int(c[:, 7].sum()),
            early=c.reshape(4, 8, 10)[[0, 3], :, 0].mean(1).tolist(),
            storm=c.reshape(4, 8, 10)[[0, 3], :, 1].mean(1).tolist(),
            payload_sha256=hashlib.sha256(g).hexdigest(),
        ),
    )


if __name__ == "__main__":
    g = history()
    if not P.exists():
        with P.open("xb") as f:
            np.savez(f, g=g)
    print(json.dumps(validation("./tmp"), indent=2))
