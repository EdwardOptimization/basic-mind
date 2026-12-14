"""Paired outer loop with no state inheritance.  Only realized R has voting rights."""

from labc import *
import tempfile

N, W, T, L = 192, 64, 256, 48 * 80
SEAT_GROUPS = N * W // 4


def rng(*v):
    return np.random.default_rng([160, 90127, *map(int, v)])


def founders(cluster):
    r = rng(cluster, 0, 1)
    pop = r.integers(-16, 17, (N, NGENE), dtype=np.int8)
    # A birth prior for smooth control. No clipping by phenotype. All 144 loci remain mutable.
    pop[:, :16] = r.integers(-4, 5, (N, 16), dtype=np.int8)
    # Left/right symmetric distribution of signed wall response. No initial side answer.
    strength = r.integers(6, 24, N, dtype=np.int8)
    pop[:, 9] = strength
    pop[:, 10] = -strength + r.integers(-2, 3, N, dtype=np.int8)
    # Independent sparse local projections. Either beacon can affect either projection.
    for j in (16, 24):
        pop[:, j : j + 8] = r.integers(-3, 4, (N, 8), dtype=np.int8)
        pop[:, j + 6 : j + 8] = r.integers(-42, 43, (N, 2), dtype=np.int8)
        pop[:, j : j + 8] *= r.integers(0, 2, (N, 8), dtype=np.int8)
    for j, lo, hi in [
        (0, 26, 48),
        (3, -9, 6),
        (12, -37, -9),
        (13, -24, 24),
        (38, -36, 25),
        (44, -43, 22),
        (86, -18, 24),
        (87, -12, 16),
        (92, -44, -9),
        (93, -48, -24),
        (94, -48, -12),
        (95, -15, 48),
        (96, -9, 42),
        (97, -38, 29),
        (98, -31, 18),
        (100, -29, 48),
        (101, -20, 40),
        (102, -20, 40),
        (103, -48, 19),
        (104, -48, -26),
        (105, -28, 46),
        (106, -48, -15),
        (107, -28, 48),
        (112, -17, 42),
        (126, -8, 39),
    ]:
        pop[:, j] = r.integers(lo, hi + 1, N, dtype=np.int8)
    return pop


def field(c, t, axis):
    rw = rng(c, t, 2)
    # Common random addresses, randomized seat order in each world. Every individual once per world.
    seats = (
        rw.integers(0, 2**32, (W, N), dtype=np.uint32)
        .argsort(1, kind="stable")
        .reshape(-1, 4)
        .astype(np.uint32)
    )
    task = np.zeros((W, 6), np.int32)
    task[:, 0] = 1410000000 + (c * T + t) * W + np.arange(W)
    task[:, 1] = rw.permutation(np.repeat(np.arange(5), [4, 12, 16, 16, 16]))
    task[:, 2] = axis == 6
    task[:, 4] = MASK[axis]
    task[:, 5] = -1
    return np.repeat(task, N // 4, 0), seats


def ballots(paid, c, t, axis):
    assignment = np.arange(N, dtype=np.uint32)
    if axis == 1:
        ix = rng(c, t, 3).permutation(np.flatnonzero(paid > 0))
        assignment[ix] = np.roll(ix, 1)
    return assignment


def season(dna, c, t, axis, pay):
    assign = ballots(pay, c, t, axis)
    credit = pay[assign]
    order = np.argsort(-credit, kind="stable").astype(np.uint8)
    eligible = int((credit > 0).sum())
    if not eligible:
        raise RuntimeError(f"extinct {c} {t} {axis}")
    random = rng(c, t, 4)
    # 12 elites or fewer when positive parents are scarce. Others mate in the positive top 48.
    elite = min(12, eligible)
    pa = order[random.integers(0, min(48, eligible), (N, 2))].astype(np.uint32)
    pa[:elite] = order[:elite, None]
    swap = random.integers(0, 2, (N, NGENE // 4), dtype=np.uint8)
    noise = random.integers(0, 256, dna.shape, dtype=np.int16)
    step = random.integers(-24, 25, dna.shape, dtype=np.int16)
    # Fixed mutation schedule, without using diagnostics or knowledge of performance level.
    coarse = 6 if t < 128 else 3 if t < 208 else 1
    change = np.where(
        noise < coarse, step, np.where(noise < coarse + 16, (step >= 0) * 2 - 1, 0)
    ).astype(np.int16)
    change[:elite] = 0
    mix = np.where(
        swap[:, :, None],
        dna[pa[:, 1]].reshape(N, -1, 4),
        dna[pa[:, 0]].reshape(N, -1, 4),
    ).reshape(dna.shape)
    born = np.clip(mix + change, -48, 48).astype(np.int8)
    return born, assign, credit, order, pa, swap, change


def witness(tmp):
    library = tmp / "parents.so"
    sp.run(
        [
            "g++",
            "-shared",
            "-fPIC",
            "-O3",
            "-std=c++17",
            str(DIR / "parents.cc"),
            "-o",
            str(library),
        ],
        check=True,
    )
    reducer = ct.CDLL(str(library)).witness
    reducer.argtypes = [ct.c_void_p] * 10

    def check(stats, ids, dna, res):
        nextgen, assign, credit, order, pa, swap, diff = res
        child = np.empty_like(dna)
        votes = np.empty(N, np.int64)
        rank = np.empty(N, np.uint8)
        inputs = [stats, ids, assign, pa, swap, diff, dna, child, votes, rank]
        assert all(x.flags.c_contiguous for x in inputs)
        assert not reducer(*[x.ctypes.data for x in inputs])
        equal(nextgen, child, "child")
        equal(credit, votes, "votes")
        equal(order, rank, "ranking")

    return check


def batch(group, run, out, check):
    mark = time.monotonic()
    pops = {k: founders(k // 8) for k in group}
    trace = {
        k: dict(
            pay=np.zeros((T, N), np.int32),
            steps=np.zeros((T, 15), np.int64),
            best=np.empty((T, NGENE), np.int8),
            receipt=np.empty((T, 32), np.uint8),
            winner=np.empty(T, np.uint8),
        )
        for k in group
    }
    rates = (out / "rates.csv").open("a", buffering=1)
    for t in range(T):
        arenas = [field(k // 8, t, k % 8) for k in group]
        plays = np.vstack([v[0] for v in arenas])
        ids = np.vstack([v[1] + N * i for i, v in enumerate(arenas)])
        full = run(np.vstack(list(pops.values())), plays, ids, L).reshape(
            len(group), SEAT_GROUPS, 4, 15
        )
        for i, k in enumerate(group):
            pop = pops[k]
            m = full[i]
            j, who = arenas[i]
            # Each sum below is bounded by 64*48*600*240, exactly representable even in double.
            paid = np.bincount(
                who.ravel(), weights=m[:, :, 0].ravel(), minlength=N
            ).astype(np.int64)
            res = season(pop, k // 8, t, k % 8, paid)
            if check:
                check(m, who, pop, res)
            child, assign, credit, order, pa, swap, diff = res
            tr = trace[k]
            tr["pay"][t] = paid
            tr["steps"][t] = m.sum((0, 1), dtype=np.int64)
            tr["winner"][t] = order[0]
            tr["best"][t] = pop[order[0]]
            # Include inputs, all 12,288 birth receipts, credit, rank, parents, recombinant and mutation draws.
            tr["receipt"][t] = np.frombuffer(
                bytes.fromhex(sha(pop, j, who, m, paid, *res)), dtype=np.uint8
            )
            pops[k] = child
            act, new, multi, quiet = map(int, tr["steps"][t, [2, 8, 10, 12]])
            rates.write(f"{k},{t},{act},{new},{quiet},{multi}\n")
        if (t + 1) % 64 == 0:
            agg = full.sum((0, 1, 2), dtype=np.int64)
            print(
                "rows",
                group,
                t + 1,
                round(time.monotonic() - mark, 2),
                "events per 1k acts",
                (1000 * agg[[8, 12, 10]] / max(1, agg[2])).round(3).tolist(),
                flush=True,
            )
    rates.close()
    for k, data in trace.items():
        np.savez_compressed(out / f"line_{k:03}.npz", **data)
    print("saved", group, round(time.monotonic() - mark, 2), flush=True)


def main():
    root, req, out = setup()
    device = req["device"]
    lines = req["lines"]
    assert len(set(lines)) == len(lines) and min(lines) >= 0 and max(lines) < 128
    if device == "cpu":
        assert lines == CANARY
    first = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        run = Runner(build(tmp, device))
        log = f"build_{device}.log"
        (out / log).write_bytes((tmp / log).read_bytes())
        check = witness(tmp) if device == "cpu" else None
        size = req["batch"]
        time.sleep(max(req.get("start_epoch", 0) - time.time(), 0))
        print("start", time.time(), flush=True)
        for start in range(0, len(lines), size):
            batch(lines[start : start + size], run, out, check)
    elapsed = time.monotonic() - first
    put(
        out / "elapsed.json",
        dict(wall=elapsed, device=device, lines=lines, per_line=T * W * N, length=L),
    )
    print("complete", elapsed, flush=True)


if __name__ == "__main__":
    main()
