import os, sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
sys.dont_write_bytecode = True
assert __debug__
Path("tmp").mkdir(exist_ok=True)
os.environ.update(
    TMPDIR=str(Path("tmp").resolve()),
    OMP_NUM_THREADS="32",
    OMP_DYNAMIC="FALSE",
    OPENBLAS_NUM_THREADS="1",
    MPLCONFIGDIR=str(Path("tmp/mpl").resolve()),
    XDG_CACHE_HOME=str(Path("tmp/cache").resolve()),
)
import time, subprocess, ctypes as ct, csv, json, hashlib, numpy as np
from provenance import ptr, P, E, R, validation, sha

arms = ["Infant-StreamDNA", "Infant-NoPlastic", "Random-InfantDNA", "J18r1", "E3"]
fields = ["front10", "rear160", "gain03", "mask40", "mask32", "Hex12", "ABA"]
folder = "../e3_scale500k_multimorph/raw/"
hexdir = "../e2_formal_three_arenas/raw/"
legacy = ["../e5_1_2a_multislot_and_readout/raw/J18r1.npz", folder + "evo_dna_500k.npz"]
models = {
    8: (folder + "quad.xml", folder + "net.bin"),
    6: (folder + "crawler.xml", folder + "crawler.bin"),
    12: (hexdir + "hex12.xml", hexdir + "hex12.bin"),
}


def check(name):
    subprocess.run(["sha256sum", "-c", "--quiet", name + ".sha256"], check=True)


def load(temp):
    m = ct.CDLL(temp + "/show.so")
    for n, paths in models.items():
        assert getattr(m, "init" + str(n))(*(p.encode() for p in paths)) == 0
    return m


def weather(first, count, n, T):
    D = n * 3 + 14
    wx = np.empty((count, T, D + 3))
    goals = np.empty((count, 2048, 2))
    z = np.empty((count, T, n, 18), "f")
    for i, s in enumerate(range(first, first + count)):
        gen = np.random.default_rng(20000 + s)
        for j, k in ((0, 16500), (16500, T)):
            wx[i, j:k, :D] = gen.normal(size=(k - j, D)) * 0.0005
            wx[i, j:k, D:] = gen.normal(size=(k - j, 3)) * 0.2
        wx[i, 1500:3000] *= 10
        a, l = np.random.default_rng(s).uniform([-np.pi, 0.6], [np.pi, 1], (2048, 2)).T
        goals[i] = np.column_stack((l * np.cos(a), l * np.sin(a)))
        z[i] = np.random.default_rng(50000 + s).standard_normal(
            (T, n, 18), dtype=np.float32
        )
    return wx, goals, z


def batch(m, n, first, count, jobs, sanity=False):
    T = 25500 if jobs[0][2] == 6 else 16500
    assert all((f == 6) == (T == 25500) for i, a, f in jobs)
    j = np.array(jobs, "i")
    g = np.stack(
        [np.load(P)["g"], np.random.default_rng(151010).standard_normal(60).astype("f")]
    )
    old = np.stack([np.load(p)["dna"] for p in legacy]).astype("d")
    assert old.shape == (2, 52) and g.shape == (2, 60) and g.dtype == "f"
    wx, goals, z = weather(first, count, n, T)
    eps = np.stack(
        [
            np.random.default_rng(40000 + s).normal(size=(T, n))
            for s in range(first, first + count)
        ]
    )
    rows = np.zeros((len(j), 600, 9))
    dig = np.zeros((len(j), 32), "u1")
    times = np.zeros((len(j), 3))
    call = getattr(m, "exam" + str(n))
    call.restype = None
    call(
        len(j),
        T,
        int(sanity),
        *map(ptr, [j, g, old, wx, goals, z, eps, rows, dig, times]),
    )
    assert (
        np.isfinite(rows).all() and np.isfinite(times).all() and not rows[:, :, 5].any()
    )
    return rows, dig, times


def sanity(m):
    archive = {
        (int(r["seed"]), r["arm"], r["test"], r["branch"], int(r["start"])): r
        for r in csv.DictReader((E / "results/exam.csv").open())
        if r["arm"] in arms[3:] and r["seed"] in ("4103", "4104")
    }
    matched = 0
    traces = {}
    for n, fs in [(8, [0, 1, 2]), (6, [3, 4]), (12, [5]), (8, [6])]:
        jobs = [
            (s, a, f)
            for s in range(2)
            for a in (3, 4)
            for f in fs
            if n != 6 or f == s + 3
        ]
        rows, dig, times = batch(m, n, 4103, 2, jobs, True)
        for (s, a, f), x, h in zip(jobs, rows, dig):
            name = ["front", "rear", "gain", "crawler", "crawler", "transfer", "aba"][f]
            key = (4103 + s, arms[a], name)
            traces["/".join(map(str, key))] = h.tobytes().hex()
            d = 510 if f == 6 else 330
            probes = [240, 450, 480] if f == 6 else [270]
            for k in range(0, d + 30 * len(probes), 30):
                b = x[k : k + 30]
                tag = ("live", k) if k < d else ("P", probes[(k - d) // 30])
                r = archive[key + tag]
                for col, v in dict(
                    sum_v=b[-1, 6],
                    caps=b[:, 1].sum(),
                    low=b[:, 2].min(),
                    sublow=b[-1, 3],
                    torque=b[:, 5].max(),
                    checks=b[:, 4].sum(),
                    used=b[-1, 7],
                    active=b[:, 8].sum(),
                ).items():
                    assert float(r[col]) == v, (key, tag, col, r[col], v)
                matched += 1
    assert len(traces) == 24 and matched == 320
    return dict(
        seeds=[4103, 4104],
        exact_blocks=matched,
        actions_and_states=matched * 1500,
        sha256=traces,
    )


def preflight(temp):
    check("frozen")
    subprocess.run(["bash", "build.sh", temp], check=True)
    audit = validation(temp)
    m = load(temp)
    audit["original_E55"] = sanity(m)
    print("Historical checks", audit["original_E55"]["exact_blocks"], flush=True)
    return m, audit


def record(seed, a, f, x, h):
    aba = f == 6
    d = 510 if aba else 330

    def v(i, j):
        return float(x[i:j, 0].sum() * 20 / (j - i))

    low = x[:d, 2].min()
    checks = int(x[:, 4].sum())
    expected = 200 * ([540, 540, 0, 540, 270, 1080, 960][f])
    assert expected == checks, (expected, checks)
    r = dict(
        seed=seed,
        arm=arms[a],
        field=fields[f],
        early=v(10, 30),
        storm=v(30, 60),
        min_up60=x[:60, 2].min(),
        up60=int(x[:60, 2].min() > 0),
        live_low=low,
        upright=int(low > 0),
        sub_low=x[:d, 3].min(),
        checks=checks,
        max_torque=x[:, 5].max(),
        trajectory_sha256=h.tobytes().hex(),
    )
    if aba:
        r.update(repair1=v(240, 270), repair2=v(450, 480), slots=int(x[479, 7]))
    else:
        r.update(adapt=v(60, 270), live270=v(270, 300), repair=v(300, 330))
    for k, label in enumerate(["A1_", "B_", "A2_"] if aba else [""]):
        b = x[d + k * 30 : d + (k + 1) * 30]
        speed = b[-1, 6] / 1.5
        caps = int(b[:, 1].sum())
        ok = int(low > 0 and b[:, 2].min() > 0 and speed >= 40)
        r.update(
            {
                label + key: val
                for key, val in dict(
                    read=speed,
                    captures=caps,
                    probe_low=b[:, 2].min(),
                    success=ok,
                    strict=int(ok and caps > 0),
                ).items()
            }
        )
    if aba:
        for col in ["success", "strict"]:
            r[col] = r["A1_" + col] * r["B_" + col] * r["A2_" + col]
            r["both_" + col] = r["A1_" + col] * r["A2_" + col]
    return r


def suite(m, dev):
    first, count, na = (8001, 8, 3) if dev else (8101, 32, 5)
    rec = []
    times = []
    curves = {}
    groups = [(8, [0, 1, 2]), (6, [3, 4])]
    if not dev:
        groups.extend([(12, [5]), (8, [6])])
    for n, fs in groups:
        jobs = [(s, a, f) for s in range(count) for a in range(na) for f in fs]
        print(time.strftime("%T"), first, n, fs, len(jobs), flush=True)
        rows, dig, tm = batch(m, n, first, count, jobs)
        for (s, a, f), x, h, (p, active, num) in zip(jobs, rows, dig, tm):
            seed = first + s
            r = record(seed, a, f, x, h)
            rec.append(r)
            times.append(
                dict(
                    seed=seed,
                    arm=arms[a],
                    field=fields[f],
                    p99_ms=p,
                    active_p99_ms=active,
                    active_ticks=int(num),
                )
            )
            if f < 4:
                curves.setdefault((s, a), []).append(x[:360, 0] * 20)
        for s in range(count):
            for a in range(na):
                ix = [i for i, key in enumerate(jobs) if key[:2] == (s, a)]
                assert np.all(rows[ix, :60] == rows[ix[0], :60])
    assert len(rec) == (120 if dev else 1120)
    assert 0 < max(t["p99_ms"] for t in times) < 0.2 and all(
        t["p99_ms"] > 0 for t in times
    )
    return (
        rec,
        times,
        np.array(
            [[np.mean(curves[s, a], axis=0) for s in range(count)] for a in range(na)]
        ),
    )


def csvtext(rows):
    import io

    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def dump(obj):
    return (
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item(),
        )
        + "\n"
    )


def produce():
    m, audit = preflight("./tmp")
    (R / "preflight.json").write_text(dump(audit))
    dev, dt, _ = suite(m, True)
    (R / "dev_per_seed.csv").write_text(csvtext(dev))
    check("frozen")
    blind, bt, curves = suite(m, False)
    for name, aba in [("blind", False), ("aba", True)]:
        (R / (name + "_per_seed.csv")).write_text(
            csvtext([r for r in blind if (r["field"] == "ABA") == aba])
        )
    (R / "timing.csv").write_text(csvtext(dt + bt))
    np.save(R / "curves.npy", curves)
    print("All lives complete", len(dev) + len(blind), flush=True)


if __name__ == "__main__":
    assert not (R / "preflight.json").exists()
    produce()
