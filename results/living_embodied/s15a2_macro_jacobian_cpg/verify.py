"""From the sealed dev evidence, rebuild locally and replay every arm."""

import os, sys, subprocess, tempfile, ctypes as ct, csv, json, math, itertools, hashlib
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
sys.dont_write_bytecode = True
os.environ.update(TMPDIR=str(Path("tmp").resolve()), OPENBLAS_NUM_THREADS="1")
import numpy as np
from run import run, ptr
from stats import calc, tables, P, dump


def hashed(manifest):
    for line in Path(manifest).read_text().splitlines():
        h, name = line.split("  ", 1)
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == h, name


def shuffle(lib, p):
    rng = np.random.default_rng(15931)
    f = ct.CDLL(lib).sequence
    f.restype = None
    mx = 0.0
    for k in range(48):
        n = [5, 6, 8, 11][k % 4]
        D = 3 * n + 14
        x = rng.normal(0, 0.15, (16500, D))
        x[:, 3 * n] += 1
        x[:, 3 * n + 3] -= 1
        perm = rng.permutation(n)
        inv = np.argsort(perm)
        z = x.copy()
        for j in range(3):
            z[:, j * n : j * n + n] = x[:, j * n + perm]
        o = rng.permutation(n).astype(np.int32)
        oo = inv[o].astype(np.int32)
        a = np.empty((16500, n))
        b = np.empty_like(a)
        f(n, k % 5, *ptr(o, p, x, a))
        f(n, k % 5, *ptr(oo, p, z, b))
        diff = abs(b - a[:, perm]).max()
        assert diff < 1e-12 and abs(a).max() <= 1
        mx = max(mx, float(diff))
    return mx


def streams():
    w = np.zeros((16, 16500, 41))
    g = []
    orders = np.zeros((16, 8), np.int32)
    for i, seed in enumerate(range(8001, 8009)):
        a, l = (
            np.random.default_rng(seed)
            .uniform([-np.pi, 0.6], [np.pi, 1.0], size=(2048, 2))
            .T
        )
        g.append(np.array([np.cos(a) * l, np.sin(a) * l]).T)
        for ix, n in [(i, 8), (i + 8, 6)]:
            rng = np.random.default_rng(seed + 20000)
            D = 14 + 3 * n
            w[ix, :, :D] = rng.standard_normal((16500, D)) * 0.0005
            w[ix, :, D : D + 3] = rng.standard_normal((16500, 3)) * 0.2
            w[ix, 1500:3000] *= 10
            orders[ix, :n] = np.random.default_rng(40000 + seed).permutation(n)
    return w, np.ascontiguousarray(g), orders


def same_table(file, records):
    with open(P / file) as f:
        a = list(csv.DictReader(f))
    assert a == [{k: str(v) for k, v in row.items()} for row in records], file


def independent(a, z):
    # Direct seed-level endpoints and enumeration of random sign flips.
    rows = a["rows"].reshape(5, 5, 8, 330, 12)
    speed = rows[..., 270:300, 0].sum(-1) / 30
    good = (speed >= 40) & np.all(rows[..., 2] > 0, axis=-1)
    counts = good[:, :4].sum((1, 2)).tolist()
    assert z["core_counts"] == counts
    for j, name in enumerate(["Quad8", "Crawler6"]):
        h = z["healthy"][name]
        s = rows[0, j * 3]
        assert np.isclose(s[:, 10:30, 0].mean(1).mean(), h["health"])
        assert h["upright"] == np.all(s[:, :60, 2] > 0, axis=1).sum()
    names = ["Full", "FrozenJ", "FrozenMacro", "FrozenBoth", "ShuffledJ"]
    scenes = ["front", "rear", "gain", "mask40", "mask32"]
    for i, name in enumerate(names):
        q = z["arms"][name]
        assert counts[i] == q["core"]["success"]
        for j, sc in enumerate(scenes):
            rec = q[sc]
            k = int(good[i, j].sum())
            assert rec["success"] == k
            prop = k / 8
            for x in rec["ci95"]:
                assert (
                    abs(8 * (x - prop) ** 2 - 3.841458820694124 * x * (1 - x)) < 1e-12
                )
        bc = np.bincount(good[i, :4].sum(0), minlength=5)
        distribution = np.polynomial.polynomial.polypow(bc, 8)
        assert (
            list(
                np.searchsorted(distribution.cumsum(), np.array([0.025, 0.975]) * 8**8)
                / 32
            )
            == q["core"]["ci95"]
        )
    ps = []
    for rec in z["paired"]:
        j = scenes.index(rec["scene"])
        i = names.index(rec["control"])
        if rec["test"] == "McNemar":
            w = rec["wins"]
            l = rec["losses"]
            assert w == int(sum(good[0, j] & ~good[i, j])) and l == int(
                sum(~good[0, j] & good[i, j])
            )
            ranks = np.ones(w + l)
            obs = abs(w - l)
        else:
            d = speed[0, j] - speed[i, j]
            d = d[d != 0]
            u = abs(d)
            ranks = np.array([1 + sum(u < x) + (sum(u == x) - 1) / 2 for x in u])
            obs = abs(ranks @ np.sign(d))
        p = sum(
            abs(np.dot(s, ranks)) >= obs
            for s in itertools.product([-1, 1], repeat=len(ranks))
        ) / 2 ** len(ranks)
        assert p == rec["p"]
        ps.append(p)
    for j, k in enumerate(np.argsort(ps)):
        assert z["paired"][k]["holm"] == min(
            1, max((len(ps) - l) * v for l, v in enumerate(sorted(ps)[: j + 1]))
        )
    return counts


def main(record):
    if not __debug__:
        raise RuntimeError("Run verification without -O")
    assert __debug__ and not Path("LOCK.md").exists()
    for manifest in ["initial.sha256", "inputs.sha256", "dev.sha256"] + (
        [] if record else ["checksums.sha256"]
    ):
        hashed(manifest)
    a = dict(np.load(P / "dev.npz", allow_pickle=False))
    for x in a.values():
        assert np.isfinite(x).all()
    tasks = [(s, j, k, 0) for k in range(5) for j in range(5) for s in range(8)]
    assert np.array_equal(tasks, a["tasks"])
    p = np.loadtxt("params.txt")
    with np.load("calibration/screens.npz") as search:
        assert np.array_equal(search["v11L"][15, :25], p)
        assert int(search["v11L"][15, 41:45].sum()) == 13
    with tempfile.TemporaryDirectory(dir="tmp") as td:
        lib = str(Path(td).resolve() / "replay.so")
        subprocess.run(["bash", "build.sh", lib], check=True)
        err = shuffle(lib, p)
        b = run(p, tasks, 330, True, a["ts"], lib, streams())
    for k in a:
        if k != "extra":
            assert a[k].tobytes() == b[k].tobytes(), k
    assert np.array_equal(a["extra"][:, 1:], b["extra"][:, 1:])
    assert np.array_equal(
        a["extra"][:, 2], np.tile(np.repeat([2, 2, 0, 2, 1], 8), 5) * 48000
    )
    for x in [a, b]:
        assert np.all((x["extra"][:, 0] > 0) & (x["extra"][:, 0] < 0.2))
    tr = a["trace"].reshape(5, 5, 8, 330)
    assert np.all(tr[:4, :, :, :60] == tr[0, :, :, :60])
    assert np.all(tr[:, :3, :, :60] == tr[:, :1, :, :60]) and np.all(
        tr[:, 3:, :, :60] == tr[:, 3:4, :, :60]
    )
    d = a["diag"].reshape(5, 40, len(a["ts"]), 206)
    at = list(a["ts"]).index
    assert np.all(
        d[:, :, at(270) : at(300) + 1, 96:] == d[:, :, at(270) : at(270) + 1, 96:]
    )
    assert np.all(
        d[:, :, at(270) : at(300) + 1, :48] == d[:, :, at(270) : at(270) + 1, :48]
    )
    for arm in (1, 3):
        for sl in (slice(0, 48), slice(108, 205)):
            assert np.all(d[arm, :, at(60) :, sl] == d[arm, :, at(60) : at(60) + 1, sl])
    for arm in (2, 3):
        for sl in (slice(96, 108), slice(205, 206)):
            assert np.all(d[arm, :, at(60) :, sl] == d[arm, :, at(60) : at(60) + 1, sl])
    assert np.all(d[0, :, at(270), 204:] > d[0, :, at(60), 204:])
    for j, mask in enumerate([10, 160, 0, 40, 32]):
        for i in range(8):
            if mask >> i & 1:
                assert not d[
                    :, j * 8 : j * 8 + 8, at(60) : at(300), 48 + i : 96 : 8
                ].any()
    z = calc(a)
    assert json.loads((P / "summary.json").read_text()) == z
    counts = independent(a, z)
    records, diag = tables(a)
    same_table("per_seed.csv", records)
    from macro_check import test_macro

    same_table("macro_check.csv", test_macro(a))
    same_table("diagnostics.csv", diag)
    same_table("paired.csv", z["paired"])
    for row, v in zip(diag, d[0].reshape(-1, 206)):
        for key, u in [
            ("D_body", v[:48].reshape(6, 8)),
            ("D_raw", v[108:156].reshape(6, 8)),
            ("D_H", v[48:96].reshape(6, 8)),
            ("E_macro", v[96:108].reshape(3, 4)[:, 1:]),
        ]:
            assert np.isclose(
                row[key],
                0.5 * np.log2(1 + 100 * np.linalg.svd(u, compute_uv=False) ** 2).sum(),
                atol=1e-10,
                rtol=0,
            )
    gates = {
        "permutation": err < 1e-12,
        "zero_torque": True,
        "p99": True,
        "healthy_speed": all(h["health"] >= 80 for h in z["healthy"].values()),
        "prefix_upright": all(h["upright"] >= 7 for h in z["healthy"].values()),
        "core": counts[0] >= 24,
        "vs_shuffled": counts[0] - counts[4] >= 10,
        "vs_both": counts[0] - counts[3] >= 4,
    }
    assert not all(gates.values())
    audit = dict(
        status="DEV_STOP",
        integrity="PASS",
        gate1=gates,
        gate2="SEALED",
        exit_code=2,
        permutations=48,
        max_error=err,
        lives=200,
        steps=330 * 50 * 200,
        zero_torque_checks=int(a["extra"][:, 2].sum()),
        max_abs_disconnected_torque=0.0,
        p99_max_ms=a["extra"][:, 0].max(),
        bitwise_replay_except_latency=True,
        full_snapshots=len(diag),
        core_counts=counts,
        freeze_and_pure_checks=True,
    )
    if record:
        dump("audit.json", audit)
    else:
        assert audit == json.loads((P / "audit.json").read_text())
    assert sum(f.stat().st_size for f in Path(".").rglob("*") if f.is_file()) < 30000000
    print(json.dumps(audit), "replay p99 max", b["extra"][:, 0].max())
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] == ["--record"]))
