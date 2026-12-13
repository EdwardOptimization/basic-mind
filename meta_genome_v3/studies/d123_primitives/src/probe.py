"""D123. CPU and CUDA replay plus a third check of charges and capacity."""

from forge import *


def validate(a, x, solo):
    balance(a)
    live = x[..., 0] > 0
    assert not x[~live].any()
    eq(live.sum(-1), a[..., 2])
    eq(live, np.arange(x.shape[-2]) < a[..., 2, None])
    signed = lambda col: (x[..., col] >> 16).astype(np.int16).astype("i4")
    death = x[..., 6] >> 24
    motor = x[..., 17] & 255
    commit = (x[..., 17] >> 8) & 255
    flags = x[..., 12] >> 24
    q = x[..., 31] & 255
    amt = signed(17)
    desire = (x[..., 35] & 65535).astype(np.int16).astype("i4")
    stock = x[..., 36] % 65536
    used = x[..., 35] >> 16
    priority = x[..., 36] >> 16
    eq(q.sum(-1), a[..., 44])
    eq((flags & 1).sum(-1), a[..., 12])
    eq((flags >> 1).sum(-1), a[..., 13])
    eq(flags & 1, (q > 0) & (death != 3))
    assert not ((flags & 1 != 0) & ((x[..., 13] & 255) < 64)).any()
    assert not ((q == 2) & (death != 3) & ((x[..., 32] & 255) < 64)).any()
    assert not ((flags == 3) & (q == 0)).any()
    assert not ((motor == 1) & (amt != 0)).any()
    assert not ((motor[..., ::2] == 1) & (amt[..., 1::2] != 0)).any()
    eq(commit, (np.arange(x.shape[-2]) % 2 == 1) & (motor != 0))
    eq(np.minimum(stock.astype("i4") - used, desire), amt)
    eq((live & (death != 0)).sum(-1), 1 - a[..., 27])
    assert (x[..., 5][..., 0] == 32768).all()
    eq(x[..., 5][..., 1:][live[..., 1:]], x[..., 18][..., :-1][live[..., 1:]])
    for col, fee, nextcol in [
        (5, 40 + (x[..., 6] & 255) + 4 * (x[..., 6] >> 8 & 255) + (x[..., 6] >> 16 & 255), 7),
        (7, (x[..., 37] >> 16), 15),
        (15, 6 * q, 16),
        (16, (x[..., 37] & 65535), 34),
        (34, -64 * amt, 18),
    ]:
        eq(x[..., col].view("i4")[live].astype("i8") - fee[live], x[..., nextcol].view("i4")[live])
    ends = np.select([x[..., c].view("i4") <= 0 for c in (7, 15, 16, 34, 18)], np.arange(1, 6))
    eq(ends[live], death[live])
    eq((x[..., 37] >> 16), 128 * (x[..., 20] & 255) + 32 * (x[..., 30] >> 16 & 255))
    assert not (amt[~live]).any()

    def seats(y):
        return y.reshape(len(x), -1, 4, x.shape[-2])

    if solo:
        eq(used, 0)
    else:
        raw = seats(np.maximum(0, desire))
        limit = seats(stock)
        eq(np.maximum(0, seats(amt)).sum(-2) <= limit.max(-2), True)
        rank = seats(priority)
        for j in range(4):
            before = (raw * (rank < rank[:, :, j : j + 1])).sum(-2)
            eq(seats(used)[:, :, j], np.minimum(before, limit[:, :, j]))
    return [int((death == j).sum()) for j in range(1, 6)]


def main(root, req, out):
    s = read(root / req)
    assert s["stage"] == 123 and s["gpu"] in hardware()[0]
    for f, v in s["files"].items():
        assert sha(HERE / f) == v
    print("D123", hardware(), os.environ["OMP_NUM_THREADS"], np.__version__, flush=True)
    tmp = out / "build"
    tmp.mkdir()
    exe = tmp / "unit"
    subprocess.run(["g++", "-std=c++17", "-O2", str(HERE / "unit.cc"), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], stdout=(out / "unit.log").open("x"), check=True)
    exe.unlink()
    gpu = compile_lib(tmp, "gpu")
    ref = compile_lib(tmp, "independent")
    host = compile_lib(tmp, "cpu")
    size = sizes(host)
    assert size == [964, 28, 284, 476, 8, 192, 192]
    n, p = 40, 32
    w = training(110_000_000, n, 12304)
    g = control(np.random.default_rng(123018), (p,), 17)
    ids = groups(n, p, 123050)
    proof = []
    examples = []
    data = []
    for k in range(9):
        cut = k if k < 5 else 0
        personal = k == 5
        worlds = w.copy()
        if k > 5:
            worlds[:, 5] = k - 5
        at = 160
        args = (g, ids, worlds, 512, personal, True, cut, at)
        a, x, dur = arena(gpu, *args)
        for fn in (host, ref):
            b, y, _ = arena(fn, *args)
            eq(a, b)
            eq(x, y)
            del b, y
        eq(a, arena(gpu, g, ids, worlds, 512, personal, False, cut, at)[0])
        fatalities = validate(a, x, personal)
        if not k:
            prefix = x[:, :, :at].copy()
        if cut:
            eq(prefix, x[:, :, :at])
        if cut == 1:
            assert not (x[:, :, at:, 31] & 255).any()
        if cut == 2:
            assert not (x[:, :, at:, 20] >> 16).any()
            assert not (x[:, :, at:, 23] >> 8 & 255).any()
            assert not (x[:, :, at:, 28] & 255).any()
            assert not (x[:, :, at:, 31] >> 8 & 255).any()
        if cut == 3:
            assert not (x[:, :, at:, 30] & 255).any()
        if cut == 4:
            assert not (x[:, :, at:, 12] >> 25).any()
        total = a.sum((0, 1), dtype=np.int64)
        proof.append([digest(a), digest(x)])
        data.append(dict(totals=total.tolist(), fatal=fatalities))
        examples.append(x[:8, :4].copy())
        print("verified", k, fatalities, "steps", total[3], "lost bids", total[42], flush=True)
        if not k:
            assert (total[[13, 14, 15, 16, 17, 19, 29, 30, 40, 42, 43, 45]] > 0).all()
        del a, x
    packet(out / "sample.npz", examples=np.stack(examples), genes=g, ids=ids, worlds=w)
    speed = []
    for amp in [8, 14]:
        g = control(np.random.default_rng(12304), (256,), amp)
        ids = groups(256, 256, 123777)
        w = training(110100000, 256, 1230222)
        times = []
        for j in range(6):
            a, _, d = arena(gpu, g, ids, w)
            times.append(d)
        b, _, dt = arena(ref, g, ids, w)
        eq(b, a)
        balance(a)
        speed.append(
            dict(
                amp=amp,
                times=times,
                moves=int(a[..., 3].sum()),
                million=float(a[..., 3].sum() / np.median(times[1:]) / 1e6),
                scalar=float(a[..., 3].sum() / dt / 1e6),
            )
        )
        proof.append(digest(a))
        print(speed[-1], flush=True)
    save(out / "result.json", dict(device=hardware(), size=size, trial=data, proof=proof, speed=speed))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve())
