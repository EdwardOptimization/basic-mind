"""Conformance on unrelated development identifiers and random DNA only. No calibration or scoring."""

from final162 import *
from audit162 import trajectory_check


def test(temp):
    x = Runner(build(temp, "gpu", True), WIDTH)
    y = Runner(build(temp, "cpu", True), WIDTH)
    compare = raw_comparator(temp)
    flags = np.tile(np.asarray(MASK, dtype=np.uint32), (16, 1))
    for p in range(7):
        s = seats(p)
        length = LAPS[p] * 88
        g, rows, _ = probe_inputs(1, 12, length, 921 + p)
        # Exercise synthetic mixed cuts with fresh worlds in the development interval.
        j, ids = plan(0, p, flags)
        many = 1 if s == 6 else 2
        j = j[:many].copy()
        ids = ids[:many].copy()
        j[:, :, 0] = rows[:many, :1]
        assert j[..., 0].min() >= 1400000000 and j[..., 0].max() < 1450000000
        args = g, j.reshape(-1, 6), ids.reshape(-1, s), length
        r, e, b = x(*args, True)
        v, h, q = y(*args, True)
        equal(e, h, "field")
        equal(b, q, "pool")
        equal(r, v, "metric")
        equal(x(*args), v, "fast")
        equal(y(*args), v, "fast_scalar")
        assert np.array_equal(
            r[..., INDEX["CASH"]], 620 * 240 + (e[..., 5] - e[..., 13]).sum(0)
        )
        prefix_test(compare, j, p, e, b)
        trajectory_check(v.reshape(*ids.shape, WIDTH), p, j[:, 0, 0])
        print("engineering", p, sha(g, j, ids), sha(v, e, b), flush=True)
        del e, h, b, q
    print("fixture OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        test(Path(t))
