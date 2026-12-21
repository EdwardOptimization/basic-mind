import env
from train import check, sign, ptr, R
import time, subprocess, ctypes as ct, csv, json, numpy as np
from pathlib import Path

C2 = Path("../s15c2_agc_abc_synaptogenesis")
old = ["A", "B-AGC", "C-NoATP"]
new = ["C-ATP", "C-ATP-NoPlastic"]
arms = old + new
fields = ["front10", "rear160", "gain03", "mask40", "mask32", "Hex12", "ABA"]
models = {
    8: "../e3_scale500k_multimorph/raw/quad.xml",
    6: "../e3_scale500k_multimorph/raw/crawler.xml",
    12: "../e2_formal_three_arenas/raw/hex12.xml",
}


def guard():
    for name in ["initial", "training", "frozen", "exam"]:
        check(name)


def genes(prior=False):
    check("frozen")
    if prior:
        check("blind_input")
        return [np.load(C2 / f"raw/arm{a}.npz")["g"] for a in "ABC"]
    return [None, None, np.load("raw/armC_atp.npz")["g"]]


def build(d):
    subprocess.run(["bash", "build_exam.sh", d], check=True)
    lib = ct.CDLL(str(d) + "/exam.so")
    lib.exam.restype = None
    return lib


def weather(first, count, n, T):
    D = n * 3 + 14
    wx = np.empty((count, T, D + 3))
    goals = np.empty((count, 2048, 2))
    for i, s in enumerate(range(first, first + count)):
        gen = np.random.default_rng(20000 + s)
        for j, k in ((0, 16500), (16500, T)):
            wx[i, j:k, :D] = gen.normal(size=(k - j, D)) * 0.0005
            wx[i, j:k, D:] = gen.normal(size=(k - j, 3)) * 0.2
        wx[i, 1500:3000] *= 10
        a, l = np.random.default_rng(s).uniform([-np.pi, 0.6], [np.pi, 1], (2048, 2)).T
        goals[i] = np.column_stack((l * np.cos(a), l * np.sin(a)))
    return wx, goals


def batch(lib, n, first, count, jobs, prior):
    T = 25500 if jobs[0][2] == 6 else 16500
    j = np.array(jobs, "i")
    g = np.zeros((3, 66), "f")
    for a, dna in enumerate(genes(prior)):
        if dna is None:
            continue
        g[a, : len(dna)] = dna
    wx, goals = weather(first, count, n, T)
    eps = np.stack(
        [
            np.random.default_rng(40000 + s).normal(size=(T, n))
            for s in range(first, first + count)
        ]
    )
    rows = np.zeros((len(j), 600, 7))
    dig = np.zeros((len(j), 32), "u1")
    times = np.zeros((len(j), 3))
    xr = np.zeros((len(j), 18, 36, 8))
    sensory = np.zeros((len(j), 250, 2, 69))
    bits = np.zeros((len(j), 18, 12), dtype=np.uint64)
    weights = np.zeros((len(j), 18, 12, 36))
    usage = np.zeros((len(j), 18, 12, 4))
    lib.exam(
        models[n].encode(),
        n,
        len(j),
        T,
        *map(
            ptr,
            [j, g, wx, goals, eps, rows, dig, times, xr, sensory, bits, weights, usage],
        ),
    )
    assert (
        all(np.isfinite(a).all() for a in (rows, times, xr)) and not rows[:, :, 5].any()
    )
    assert np.all(times[:, :2] > 0) and times[:, :2].max() < 0.2
    return rows, dig, times, xr, sensory, bits, weights, usage


def receptor_power(trace, n):
    # Independent NumPy recurrence from raw measurements for every receptor.
    raw = trace[:, 0, : 33 + 3 * n]
    seen = trace[:, 1, : 33 + 3 * n]
    avg = raw[0].copy()
    var = np.zeros_like(avg)
    assert not seen[0].any()
    pred = np.zeros_like(seen)
    for t in range(1, 250):
        delta = raw[t] - avg
        avg += 0.01 * delta
        var = 0.99 * var + 0.01 * delta * delta
        pred[t] = 0.25 * (raw[t] - avg) / np.sqrt(var + 0.05**2)
    assert np.max(np.abs(pred - seen)) < 1e-13
    mean_sq = np.square(trace[:, :, : 33 + 3 * n]).mean(0)
    return np.column_stack(
        [mean_sq[:, :30], mean_sq[:, 33:].reshape(2, n, 3).mean(1), mean_sq[:, 30:33]]
    )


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
        arm=a,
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
        r.update(repair1=v(240, 270), repair2=v(450, 480))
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


def cohort(lib, dev, prior):
    assert not (dev and prior)
    labels = old if prior else [None, None, *new]
    ids = [0, 1, 2] if prior else [2, 3]
    label = labels[2]
    guard()
    first, count = (8001, 8) if dev else (8101, 32)
    if not dev:
        check("dev")
        check("blind_input")
    rec = []
    times = []
    data = {}
    starts = {}
    masks = {}
    groups = [(8, [0, 1, 2]), (6, [3, 4]), (8, [6])]
    if not dev:
        groups.append((12, [5]))
    for n, fs in groups:
        jobs = [(s, a, f) for s in range(count) for a in ids for f in fs]
        print(time.strftime("%T"), first, n, fs, len(jobs), flush=True)
        rows, dig, tm, xr, sen, bits, weights, usage = batch(
            lib, n, first, count, jobs, prior
        )
        for (s, a, f), x, h, (p, active, num), rr, trace, bitmap, mw, use in zip(
            jobs, rows, dig, tm, xr, sen, bits, weights, usage
        ):
            if a in (1, 2):
                key = f"{labels[a]}_{n}_{first + s}"
                val = receptor_power(trace, n)
                if key in starts:
                    assert np.array_equal(starts[key], val)
                starts[key] = val
            else:
                assert not trace.any()
            seed = first + s
            rec.append(record(seed, labels[a], f, x, h))
            times.append(
                dict(
                    seed=seed,
                    arm=labels[a],
                    field=fields[f],
                    p99_ms=p,
                    active_p99_ms=active,
                    active_ticks=int(num),
                )
            )
            if a == 2:
                assert not rr[0].any()
                r = rr[: 18 if f == 6 else 12]
                assert np.array_equal(
                    np.diff(r[:, :, 0], axis=0), r[1:, :, 3] - r[1:, :, 4]
                )
                assert (
                    (r[:, :, 0] >= 0) & (r[:, :, 0] <= n) & (r[:, :, 1] <= r[:, :, 0])
                ).all()
                name = label + "_" + fields[f]
                data.setdefault(name, []).append(r.copy())
                mw = mw[: len(r), :n]
                use = use[: len(r), :n]
                assert np.allclose(
                    np.abs(mw).sum(axis=1), r[:, :, 2], rtol=1e-14, atol=1e-14
                )
                assert np.isfinite(use).all() and not use[0].any()
                assert (use[:, :, 0] >= 0).all() and (
                    use[:, :, 0] <= use[:, :, 1]
                ).all()
                assert np.array_equal(use[:, :, 2:].sum(1), r[:, :, 3:5].sum(1))
                data.setdefault(name + "_mw", []).append(mw[[0, 1, 2, 9, 11]].copy())
                data.setdefault(name + "_use", []).append(use.copy())
                assert not bitmap[:, n:].any() and not bitmap[len(r) :].any()
                unpack = (
                    bitmap[: len(r), :n, None] >> np.arange(36, dtype="uint64")
                ) & 1
                assert np.array_equal(unpack.sum(1), r[:, :, 0])
                assert (np.diff(r[:, :, 5], axis=0) >= 0).all() and (
                    r[:, :, 5] >= r[:, :, 0]
                ).all()
                assert (r[:, :, 6:] <= r[:, :, :1]).all()
                assert not mw[unpack == 0].any()
                assert np.array_equal(
                    np.diff(unpack.sum(2).astype(int), axis=0),
                    use[1:, :, 2] - use[1:, :, 3],
                )
                masks.setdefault(name, []).append(bitmap[: len(r), :n].copy())
            else:
                assert not rr.any()
        grid = rows.reshape(count, len(ids), len(fs), 600, 7)
        assert np.all(grid[:, :, :, :60] == grid[:, :, :1, :60])
        if not prior:
            assert np.array_equal(grid[:, 0, :, :60], grid[:, 1, :, :60])
    assert len(rec) == count * len(ids) * (6 if dev else 7)
    return rec, times, {k: np.stack(v) for k, v in data.items()}, starts, masks


def historical(rec, struct, starts, masks):
    # Compare all exported measurements including the digest of every native trajectory.
    for path, content in split(rec, False).items():
        with (C2 / "results" / path).open() as f:
            origin = [r for r in csv.DictReader(f) if r["arm"] in ("A", "B", "C")]
        ours = list(csv.DictReader(content.splitlines()))
        assert len(origin) == len(ours)
        for row, r in zip(origin, ours):
            r["arm"] = "ABC"[old.index(r["arm"])]
            assert row == r, (row, r)
    with (
        np.load(C2 / "results/blind_structural.npz") as x,
        np.load(C2 / "results/blind_sensors.npz") as z,
    ):
        for f in fields:
            assert x[f].tobytes() == struct["C-NoATP_" + f].tobytes()
            assert z[f].tobytes() == np.asarray(masks["C-NoATP_" + f]).tobytes()
        for k, v in starts.items():
            assert (
                z[k.replace("C-NoATP", "C").replace("B-AGC", "B")].tobytes()
                == v.tobytes()
            )
    assert len(rec) == 672
    print("C2 replay matched: 672/672, sensor and synapse traces exact", flush=True)


def suite(lib, dev):
    if dev:
        return cohort(lib, True, False)
    before = cohort(lib, False, True)
    historical(before[0], *before[2:])
    after = cohort(lib, False, False)
    return tuple(a + b if isinstance(a, list) else a | b for a, b in zip(before, after))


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


def split(rec, dev):
    prefix = "dev_" if dev else ""
    return {
        prefix + name + "_per_seed.csv": csvtext(
            [r for r in rec if (r["field"] == "ABA") == aba]
        )
        for name, aba in [("single" if dev else "blind", False), ("aba", True)]
    }


def store(lib, dev):
    rec, times, x, starts, masks = suite(lib, dev)
    prefix = "dev" if dev else "blind"
    files = split(rec, dev)
    files[prefix + "_timing.csv"] = csvtext(times)
    for path, content in files.items():
        with (R / path).open("x") as out:
            out.write(content)
    p = R / (prefix + "_structural.npz")
    with p.open("xb") as out:
        np.savez_compressed(out, **x)
    q = R / (prefix + "_sensors.npz")
    with q.open("xb") as out:
        np.savez_compressed(out, **starts, **masks)
    sign(
        prefix,
        ["exam.sha256" if dev else "blind_input.sha256", p, q, *[R / i for i in files]],
    )


def old_lock():
    import hashlib

    guard()
    check("dev")
    names = [f"raw/arm{a}.npz" for a in "ABC"] + [
        "results/" + f
        for f in [
            "blind_per_seed.csv",
            "aba_per_seed.csv",
            "blind_structural.npz",
            "blind_sensors.npz",
        ]
    ]
    for manifest, items in [
        ("frozen", names[:3]),
        ("blind", names[3:]),
        ("checksums", names),
    ]:
        entries = {
            filename: d
            for d, filename in (
                line.split(maxsplit=1)
                for line in (C2 / (manifest + ".sha256")).read_text().splitlines()
            )
        }
        for name in items:
            assert hashlib.sha256((C2 / name).read_bytes()).hexdigest() == entries[name]
    sign(
        "blind_input",
        [
            "dev.sha256",
            models[12],
            *[
                C2 / x
                for x in names + ["frozen.sha256", "blind.sha256", "checksums.sha256"]
            ],
        ],
    )


if __name__ == "__main__":
    guard()
    lib = build("./tmp")
    store(lib, True)
    guard()
    check("dev")
    old_lock()
    store(lib, False)
