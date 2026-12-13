"""I/O sizing with repeated calibration bytes. No environment calls."""

from stream4 import *
from concurrent.futures import ThreadPoolExecutor
import sys, tempfile, time


def run(path):
    z = np.load(path / "sample6.npz")
    p = z["pool"]
    f = z["tape"][:, :2]
    rounds = 6
    copies = 16
    begin = time.perf_counter()
    sources = [np.tile(q, (rounds, copies, 1, 1)) for q in (f, p)]
    seconds = lambda: round(time.perf_counter() - begin, 3)
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(max_workers=4) as threads:
        directory = Path(d)
        nr = sum(q.nbytes for q in sources)
        print("training fixture duplicated", sources[0].shape, nr, "bytes", seconds())
        alt = [q.copy() for q in sources]
        proof = [attest(threads, x, y) for x, y in zip(sources, alt)]
        print("direct and hash", seconds())
        check = Prefix(*sources, 320)
        ends = 16 * (15 + np.arange(32, dtype="i4") % 6)
        ticks = check.compare(threads, *alt, ends)
        print("prefix", ticks, seconds())
        del alt, check
        file = directory / "rows"
        with WriteLog(file, len(sources[0]), 6) as w:
            w.append(threads, *sources)
        size = file.stat().st_size
        print("archive", size, round(size / np.prod(sources[0].shape[:3]), 3), "bytes/tick", seconds())
        with Log(file) as w:
            received = restore(threads, w, 0, 32)
        full = [attest(threads, x, y) for x, y in zip(sources, received)]
        assert proof == full
        print("restored and compared", full, seconds())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
