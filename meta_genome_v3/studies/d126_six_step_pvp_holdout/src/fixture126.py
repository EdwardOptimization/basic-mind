"""No D126 data. Exercise both actors with constructed, full-length synthetic histories."""

from frame126 import *
from collections import Counter


def reject(folder, contracts, states):
    # A paired mutation can evade cross-device comparison. It must not evade the raw reader.
    x, t, h = states

    def corrupt(a, address, mask, tag):
        a[address] ^= mask
        count, where = book(folder / "ledger.so", contracts, states, False)
        if not count:
            raise AssertionError((tag, "accepted"))
        a[address] ^= mask
        print("rejected", tag, where.tolist())

    corrupt(x, (0, 0, 1), 1, "counterfeit surplus")
    corrupt(t, (0, 0, 0, 37), 1 << 16, "unpaid synthesis")
    corrupt(t, (0, 0, 3, 17), 1 << 16, "wrong receipt")
    corrupt(t, (0, 0, 1, 35), 32 << 16, "false predecessor")
    corrupt(t, (0, 0, 1, 6), 1 << 16, "idle slot tax")
    corrupt(t, (0, 0, 1, 40), 256, "law")
    corrupt(t, (0, 0, 1, 41), 1 << 24, "latch")
    corrupt(t, (0, 10, 0, 8), 1, "fork prehistory")
    corrupt(h, (0, 10, 455), 1, "fork memory")
    rows = np.argwhere(((t[..., 12] >> 24) & 1) != 0)
    assert len(rows)
    ix = tuple(map(int, rows[0]))
    mask = int(t[ix + (13,)]) & 192
    assert mask
    corrupt(t, ix + (13,), mask, "unbacked successor")
    deaths = np.argwhere(x[..., 2] < t.shape[-2])
    assert len(deaths)
    dead = tuple(map(int, deaths[0]))
    corrupt(t, dead + (int(x[dead + (2,)]), 1), 1, "afterlife")
    book(folder / "ledger.so", contracts, states)


def stress(build, n):
    totals = np.zeros(80, np.int64)
    reached = np.zeros(10, np.int64)
    contests = 0
    checks = 0
    hits = 0
    counts = Counter()
    clock = time.perf_counter()
    for gen in range(n):
        for p in (0, 3, 6, 2, 4, 1, 5):
            width = 24 if not team(p) else 4
            s = synthetic(p, width, 10000 + 5000 * gen + p * 100)
            z = controls(44 + gen * 93 + p)
            if gen % 4 == 1:
                z[:] = 0
                z[[0, 1, 4, 5, 6, 7, 8, 9], 64] = 38
                z[[0, 1, 4, 5, 6, 7, 8, 9], 64 + 20 * 9] = -16 if gen % 8 == 1 else 16
            if gen % 4 in [2, 3]:
                rng = np.random.default_rng(gen + 78727 * p)
                for j, row in enumerate(z):
                    m = 200 if j == 3 else 304 if j == 2 else 284
                    a = 48 if gen % 4 == 2 else 10
                    row[:m] = rng.integers(-a, a + 1, m, dtype="i1")
            a = run(build / "gpu.so", z, s)
            b = run(build / "independent.so", z, s)
            identical(a, b, (p, gen))
            del b
            rec = book(build / "ledger.so", s, a)
            if gen == p == 0:
                reject(build, s, a)
            # Validate all additive fields with independent, direct cuts of the event tape.
            x, t, h = a
            v = rec[:, :, 0]
            totals += v.sum(axis=(0, 1))
            for i in range(10):
                reached[i] += int(h[s[:, :, 8] == i, 0].sum())
            counts.update(x[..., 26].ravel().tolist())
            for j in range(min(2, width)):
                cut = int(s[j, 0, 7]) * 6
                stages = [i * 192 + stream(s[j, 0, 0], i, 505) % 32 for i in range(1, 7)]
                stops = 1 if p == 6 else 6 if p % 3 == 1 else 2
                boundaries = [0] + [z * 6 for z in stages[:stops]] + [t.shape[2]]
                ranges = [
                    (0, t.shape[2]),
                    (0, cut),
                    (cut, t.shape[2]),
                    (cut - 128 * 6, cut),
                    (t.shape[2] - 256 * 6, t.shape[2]),
                ]
                ranges += list(zip(boundaries, boundaries[1:])) + [(0, 0)] * (6 - stops)
                ranges += [(e, e + 32 * 6) for e in boundaries[1:-1]] + [(0, 0)] * (6 - stops)
                assert len(ranges) == 18
                for k, (a0, end) in enumerate(ranges):
                    y = t[j, :5, a0:end]
                    trade = y[..., 17] & 255
                    values = (y[..., 17] >> 16).astype("i2").astype("i8")
                    charge = y[..., 5].astype("i8") - y[..., 7].view("i4") - 40 * (y[..., 0] != 0)
                    for col, vector in [
                        (2, y[..., 0] > 0),
                        (3, trade > 0),
                        (5, charge),
                        (8, 64 * values.clip(0)),
                        (9, 64 * (-values).clip(0)),
                        (22, y[..., 19] & 65535),
                        (36, y[..., 37] >> 16),
                        (38, trade == 1),
                        (39, (trade > 0) & ((y[..., 12] & 255) == 0)),
                        (40, (y[..., 30] & 255) > 0),
                    ]:
                        eq(rec[j, :5, k, col], vector.sum(axis=-1))
                        checks += 5
            hits += v.size // 80
            if team(p):
                paid = ((t[..., 17] >> 16).astype("i2") > 0).reshape((width, -1, 6, t.shape[2])).sum(axis=2)
                assert (paid <= 1).all()
                bids = (t[..., 35].astype("i2") > 0).reshape((width, -1, 6, t.shape[2])).sum(axis=2)
                eq(paid, (bids > 0).astype("i8"))
                contests += int((bids > 1).sum())
            del rec, t, x, a, h
        print("synthetic round", gen + 1, "of", n, "elapsed", round(time.perf_counter() - clock, 2), flush=True)
    assert (
        reached.min() > 0
        and contests > 0
        and min(totals[i] for i in [12, 13, 15, 16, 29, 34, 40, 44, 61, 79]) > 0
    )
    print("boundary by program", reached.tolist())
    print("distinct causes", dict(counts))
    print(
        "PASS",
        hits,
        "artificial births",
        totals[3],
        "moves",
        checks,
        "window fields",
        contests,
        "competing claims",
    )
    print(
        "instruments",
        dict(
            zip(
                [METRICS[i] for i in [13, 15, 29, 34, 40, 44, 61, 79]],
                [int(totals[i]) for i in [13, 15, 29, 34, 40, 44, 61, 79]],
            )
        ),
    )


if __name__ == "__main__":
    stress(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
