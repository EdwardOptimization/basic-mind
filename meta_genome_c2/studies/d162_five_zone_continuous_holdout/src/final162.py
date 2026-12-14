"""One pass over held-out panels, then bounded in-memory conformance blocks. No raw state files."""

from design162 import *
from contacts import contact, emit
from concurrent.futures import ThreadPoolExecutor
import tempfile


def commitment(pool, fields, body):
    # Fixed 8 time partitions. Digest is independent of thread scheduling.
    pieces = np.linspace(0, len(fields), 9, dtype=int)

    def digest(q):
        return sha(fields[pieces[q] : pieces[q + 1]], body[pieces[q] : pieces[q + 1]])

    return list(pool.map(digest, range(8)))


def raw_comparator(tmp):
    lib = tmp / "compare.so"
    sp.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-fopenmp",
            str(DIR / "prefix.cc"),
            "-o",
            str(lib),
        ],
        check=True,
    )
    test = ct.CDLL(str(lib)).prefix
    test.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 4
    return test


def prefix_test(check, j, p, f, b):
    n, arms_count, _ = j.shape
    s = seats(p)
    until = j[:, :, 3].copy()
    until[:, 0] = 0
    if p < 3:
        until[:, : len(AXES)] = 0
    elif p == 6:
        until[:, 2] = 0
    code = check(
        f.ctypes.data, b.ctypes.data, until.ctypes.data, n, arms_count, s, len(f)
    )
    if code:
        raise ValueError(("fork differs", p, code))
    return int(until.sum()) * s


def full(run, dna, modes, clusters, out):
    records = {}
    saved = {}
    for p in range(7):
        seq = [plan(c, p, modes) for c in clusters]
        s = seats(p)
        jobs = np.stack([x[0] for x in seq])
        ids = np.stack([x[1] for x in seq])
        m = run(dna, jobs.reshape(-1, 6), ids.reshape(-1, s), LAPS[p] * 88)
        m = m.reshape(*ids.shape, WIDTH)
        for i, c in enumerate(clusters):
            key = f"c{c:02}p{p}"
            records[key] = dict(
                input=sha(*seq[i]), summary=sha(m[i]), shape=list(m[i].shape)
            )
            saved[key] = m[i]
        print("GPU", PANEL[p], "rows", m.size // WIDTH, flush=True)
    for c in clusters:
        np.savez_compressed(
            out / f"c{c:02}.npz", **{f"p{p}": saved[f"c{c:02}p{p}"] for p in range(7)}
        )
    put(out / "blocks.json", records)
    return saved


def spot(run, other, dna, modes, clusters, compare, out):
    mark = time.monotonic()
    attestation = {}
    records = []
    pre = positions = 0
    metrics = np.zeros(6)
    libc = ct.CDLL(None)
    memcmp = libc.memcmp
    memcmp.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    with ThreadPoolExecutor(8) as pool:
        for c in clusters:
            for p in range(7):
                t = time.monotonic()
                key = f"c{c:02}p{p}"
                n = sample_count(c, p)
                s = seats(p)
                j, i = plan(c, p, modes)
                j = j[:n]
                i = i[:n]
                args = (dna, j.reshape(-1, 6), i.reshape(-1, s), 88 * LAPS[p], True)
                m, f, b = run(*args)
                metrics[0] += time.monotonic() - t
                positions += b.size // POOL
                digest_info = dict(
                    input=sha(j, i),
                    result=sha(m),
                    positions=b.size // POOL,
                    actual=int(np.count_nonzero(f[..., 3])),
                    live=int(np.count_nonzero(f[..., 0])),
                )
                if other is not None:
                    t = time.monotonic()
                    v, events, state = other(*args)
                    metrics[1] += time.monotonic() - t
                    t = time.monotonic()
                    equal(m, v, key)
                    for x, y in [(f, events), (b, state)]:
                        if memcmp(x.ctypes.data, y.ctypes.data, x.nbytes) != 0:
                            equal(x, y, key)
                    del x, y, v, events, state
                    metrics[2] += time.monotonic() - t
                    t = time.monotonic()
                    pre += prefix_test(compare, j, p, f, b)
                    metrics[3] += time.monotonic() - t
                    t = time.monotonic()
                    # First planned row (main, rotation 0); paired unchanged-complex is row-arm 1.
                    for ix in [0, 1] if p == 6 else [0]:
                        records.append(
                            contact(
                                c, 6 + ix if p == 6 else p, 0, f[:, ix, 0], b[:, ix, 0]
                            )
                        )
                    metrics[4] += time.monotonic() - t
                t = time.monotonic()
                digest_info["fields_then_pools"] = commitment(pool, f, b)
                metrics[5] += time.monotonic() - t
                attestation[key] = digest_info
                del m, f, b
            print(
                "spot cluster",
                c,
                positions,
                round(time.monotonic() - mark, 2),
                flush=True,
            )
    if other is not None:
        assert len(records) == 128
        emit(records, out / "terminal.z")
    put(out / "spot.json", attestation)
    put(
        out / "spot_time.json",
        dict(
            seconds=time.monotonic() - mark,
            positions=positions,
            common_prefix_positions=pre,
            scalar=other is not None,
            sec_gpu_scalar_compare_prefix_observer_hash=metrics.tolist(),
        ),
    )
    return attestation


def main():
    root, req, out = setup()
    local = req["host"] == "rtx"
    assert sha(root / "inputs" / "FROZEN.json") == req["freeze"]
    dna, modes = deployment(root / "inputs")
    clusters = req["clusters"]
    assert clusters == (list(range(10)) if local else [0, *range(10, 16)])
    assert not list(out.glob("c??.npz"))
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        with ThreadPoolExecutor(3) as w:
            a = w.submit(build, temp, "gpu", True)
            if local:
                b = w.submit(build, temp, "cpu", True)
                d = w.submit(raw_comparator, temp)
            run = Runner(a.result(), WIDTH)
            other = Runner(b.result(), WIDTH) if local else None
            test = d.result() if local else None
        for log in temp.glob("*.log"):
            (out / log.name).write_bytes(log.read_bytes())
        compiled = time.monotonic()
        # Wall-clock barrier only. No environment, policy or random number uses this timestamp.
        delay = float(req["start_epoch"]) - time.time()
        if delay > 0:
            time.sleep(delay)
        t0 = time.monotonic()
        stamp = time.time()
        saved = full(run, dna, modes, clusters, out)
        t1 = time.monotonic()
        info = spot(
            run, other, dna, modes, list(range(16)) if local else clusters, test, out
        )
        for key, x in saved.items():
            c, p = int(key[1:3]), int(key[-1])
            assert info[key]["result"] == sha(x[: sample_count(c, p)])
        t2 = time.monotonic()
        put(
            out / "elapsed.json",
            dict(
                start_epoch=stamp,
                total=t2 - start,
                build=compiled - start,
                barrier=t0 - compiled,
                primary=t1 - t0,
                sample=t2 - t1,
                host=req["host"],
            ),
        )
        print("validated", round(t2 - start, 3), flush=True)


if __name__ == "__main__":
    main()
