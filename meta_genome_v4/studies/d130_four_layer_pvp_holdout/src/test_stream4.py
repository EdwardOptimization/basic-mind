"""Generic container tests on the initial calibration records and random arrays."""

from stream4 import *
from concurrent.futures import ThreadPoolExecutor
import tempfile, sys


def check(f, s):
    n, p = f.shape[1:3]
    t = len(f)
    a = np.zeros((n, p, 44), "i4")
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=4) as workers:
        path = Path(tmp) / "packed"
        left = np.ascontiguousarray(np.tile(f, (1, 8, 1, 1)))
        right = np.ascontiguousarray(np.tile(s, (1, 8, 1, 1)))
        n *= 8
        end = np.random.default_rng(15).integers(2, t, size=n, dtype="i4")
        prefix = Prefix(left, right, int(end.max()))
        assert p * int(end.sum()) == prefix.compare(workers, left, right, end)
        for i in range(n):
            left[end[i], i, -1, -1] ^= 16
            right[end[i], i, 0, 0] ^= 4
        prefix.compare(workers, left, right, end)
        for bank, index in [(left, 0), (right, n - 1), (left, n // 3), (right, n // 3)]:
            idx = int(end[index]) - 1
            bank[idx, index, -1, -1] ^= 1
            try:
                prefix.compare(workers, left, right, end)
            except ValueError:
                pass
            else:
                raise AssertionError("missed altered prefix")
            bank[idx, index, -1, -1] ^= 1
        with WriteLog(path, t, p) as x:
            for start in range(0, n, 3):
                x.append(workers, left[:, start : start + 3], right[:, start : start + 3])
        with Log(path) as log:
            for start in range(0, n, 7):
                end = min(start + 7, n)
                g, h = restore(workers, log, start, end)
                pairs = np.tile(a[:1], (end - start, 1, 1))
                compare_batch(
                    workers, (pairs, g, h), (pairs, left[:, start:end].copy(), right[:, start:end].copy())
                )
                field, tissue = restore(workers, log, start, end, False)
                assert tissue is None
                exact(field, g)
        print("ok", t, n, p, path.stat().st_size)


if __name__ == "__main__":
    for k in [1, 4, 6]:
        with np.load(Path(sys.argv[1]) / f"sample{k}.npz") as z:
            check(z["tape"][:, :2].copy(), z["pool"])
    r = np.random.default_rng(83275)
    check(
        r.integers(-2147483648, 2147483647, size=(720, 2, 1, 64), dtype="i4"),
        r.integers(0, 256, size=(720, 2, 1, 2040), dtype="u1"),
    )
