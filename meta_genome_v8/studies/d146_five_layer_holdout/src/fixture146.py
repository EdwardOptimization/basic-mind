"""Synthetic post-freeze engineering fixtures. No access to deployment weights or scores."""

from final146 import *

with tempfile.TemporaryDirectory() as d:
    temp = Path(d)
    if len(sys.argv) == 3:
        libs = sys.argv[1:]
    else:
        libs = [build(temp, k, True) for k in ("gpu", "cpu")]
    cuda, cpu = [Runner(s, WIDTH) for s in libs]
    compare = raw_comparator(temp)
    gc = np.random.default_rng(146308).integers(-32, 33, (160, NGENE), dtype=np.int8)
    for p in [1, 3, 6]:
        s = seats(p)
        j, i = plan(0, p, np.tile(np.array(MASK), (16, 1)))
        j = j[:2].copy()
        i = i[:2]
        for k in range(2):
            j[k, :, 0] = w = 1048055000 + 10 * p + k
            if p != 6:
                start = phase_boundaries(w, p)[0] * 56
                j[k, :, 1] = start * 256 + p % 3
                j[k, :, 3] = np.where(j[k, :, 4] == 1, 56, start)
        assert j[:, :, 0].max() < 1050000000
        args = (gc, j.reshape(-1, 6), i.reshape(-1, s), 56 * LAPS[p])
        a, f, b = cuda(*args, True)
        h, e, y = cpu(*args, True)
        equal(a, cuda(*args))
        equal(a, h)
        equal(f, e)
        equal(b, y)
        print(
            "fixture panel",
            p,
            "sample positions",
            b.size // POOL,
            "prefix positions",
            prefix_test(compare, j, p, f, b),
            flush=True,
        )
        del f, e, b, y
    print("OK")
