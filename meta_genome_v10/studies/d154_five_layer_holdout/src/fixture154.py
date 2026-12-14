"""Synthetic post-freeze engineering fixtures. No access to deployment weights or scores."""

from final154 import *

with tempfile.TemporaryDirectory() as d:
    temp = Path(d)
    if len(sys.argv) == 3:
        libs = sys.argv[1:]
    else:
        libs = [build(temp, k, True) for k in ("gpu", "cpu")]
    cuda, cpu = [Runner(s, WIDTH) for s in libs]
    compare = raw_comparator(temp)
    gc = np.random.default_rng(154308).integers(-32, 33, (160, NGENE), dtype=np.int8)
    for p in range(7):
        s = seats(p)
        j, i = plan(0, p, np.tile(np.array(MASK), (16, 1)))
        j = j[:2].copy()
        i = i[:2]
        for k in range(2):
            j[k, :, 0] = w = 1248055000 + 10 * p + k
            if p != 6:
                start = phase_boundaries(w, p)[0] * 56
                j[k, :, 1] = start * 256 + p % 3
                j[k, :, 3] = np.where(j[k, :, 4] == 1, 56, start)
        assert j[:, :, 0].max() < 1250000000
        args = (gc, j.reshape(-1, 6), i.reshape(-1, s), 56 * LAPS[p])
        a, f, b = cuda(*args, True)
        h, e, y = cpu(*args, True)
        equal(a, cuda(*args))
        equal(a, h)
        equal(f, e)
        equal(b, y)
        assert not np.any(a[:, :, INDEX["PREVIEW_ERR"]])
        # Independent sums from individual action traces, including the poison recurrence burden.
        for row in range(len(a)):
            for seat in range(s):
                x = f[:, row, seat]
                after = int(j.reshape(-1, 6)[row, 1] >> 8)
                z = x[after:]

                def check(name, value):
                    assert a[row, seat, INDEX[name]] == value, (
                        p,
                        row,
                        seat,
                        name,
                        a[row, seat, INDEX[name]],
                        value,
                    )

                check("POST_ACT", (z[:, 3] != 0).sum())
                check("POST_LOOP", z[z[:, 3] != 0, 48].sum())
                check("POST_BUMP", (z[:, 4] == 3).sum())
                check("POST_HARM", (z[:, 4] == 6).sum())
                scars = {}
                revisits = cross = 0
                for hit in z[z[:, 4] == 6]:
                    addr = int(hit[35]) >> 7 & 7, int(hit[8])
                    use = (int(hit[19]), int(hit[44]))
                    if addr in scars:
                        s0, c0 = scars[addr]
                        revisits += 1
                        cross += int(use[0] == s0 and use[1] != c0)
                    scars[addr] = use
                check("POST_HARM_REPEATED", revisits)
                check("POST_HARM_CROSS", cross)
                check("POST_BROAD", z[:, 50].sum())
                check("POST_PROTECTED", z[:, 51].sum())
                check("POST_GUARD", z[:, 52].sum())
                check("POST_UNCOVER", z[:, 53].sum())
                check("POST_RELAX", (z[:, 54] != 0).sum())
                check("POST_BOUNDED", z[:, 55].sum())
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
