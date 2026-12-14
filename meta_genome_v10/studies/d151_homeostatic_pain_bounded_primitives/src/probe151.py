from lab10 import *
import tempfile

root, req, out = setup()
start = time.monotonic()
with tempfile.TemporaryDirectory() as tmp:
    e = Path(tmp) / "unit"
    sp.run(["g++", "-O3", "-std=c++17", str(DIR / "unit.cc"), "-o", str(e)], check=True)
    with (out / "unit.txt").open("w") as log:
        sp.run([str(e)], stdout=log, check=True)
    cpu = Runner(build(Path(tmp), "cpu"))
    gpu = Runner(build(Path(tmp)))
    for fn in Path(tmp).glob("*.log"):
        (out / fn.name).write_bytes(fn.read_bytes())
    time.sleep(max(0, req.get("start_epoch", 0) - time.time()))
    print("start", time.time(), flush=True)
    records = []
    tot = np.zeros(15, np.int64)
    hits = np.zeros(8, np.int64)
    severity = np.zeros(6, np.int64)
    for i in range(12):
        s = [1, 4, 6][i % 3]
        x = probe_inputs(s, 336 // s, 384, 151 + i)
        a = gpu(*x, 384, True)
        b = cpu(*x, 384, True)
        for j in range(3):
            equal(a[j], b[j], (i, j))
        equal(gpu(*x, 384), b[0])
        equal(cpu(*x, 384), b[0])
        tot += a[0].sum((0, 1))
        hits += np.bincount(a[1][..., 4].reshape(-1), minlength=8)
        severity += np.bincount(a[1][..., 12].reshape(-1), minlength=6)
        records.append([s, sha(*x), *(sha(u) for u in a)])
        del a, b
    put(
        out / "probe.json",
        dict(
            chunks=records,
            fields=FIELDS,
            pool=POOL,
            positions=12 * 336 * 384,
            totals=tot.tolist(),
            contacts=hits.tolist(),
            mortality=severity.tolist(),
            differences=0,
        ),
    )
    runs = []
    for n in [12288, 49152, 98304]:
        x = probe_inputs(4, n // 4, 384)
        m = gpu(*x, 384)
        tick = time.monotonic()
        for _ in range(15):
            t = gpu(*x, 384)
        dt = (time.monotonic() - tick) / 15
        equal(t, m)
        runs.append(
            dict(
                births=n,
                seconds=dt,
                actions_s=int(t[:, :, 2].sum() / dt),
                ticks_s=int(t[:, :, 1].sum() / dt),
            )
        )
    put(out / "rate.json", runs)
    print(tot, hits, severity, runs, time.monotonic() - start, flush=True)
