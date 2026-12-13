"""Scale the synthetic block to the production shape without opening the evaluation bank."""

from terminal130 import *
from stream4 import restore
from tape4 import Log
import tempfile


def check(path):
    x = bank(path, True)
    d = read(path, "p_repeat", True)
    setting = path / "probe"
    t = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=30) as workers:
        f = Path(tmp) / "large"
        roster, w, span, mods, ends, ts = planned("p_repeat", d, 3, 0, 48)
        args = (x, roster, w, span, mods, True, 1)
        top = run(setting / "gpu.so", *args)
        reference = run(setting / "scalar.so", *args)
        digest1 = compare_batch(workers, top, reference)
        del reference
        scores, events, states, _ = top
        receipts, other = measures(
            (setting / "account.so", setting / "inspect.so"), scores, events, states, w, mods, ends
        )
        with WriteLog(f, span, 6) as w0:
            w0.append(workers, events, states)
        raw = events.nbytes + states.nbytes
        del top, events, states
        with Log(f) as z:
            frames, pools = restore(workers, z, 0, 48)
        assert [attest(workers, u) for u in [scores, frames, pools]] == digest1
        print(
            "full synthetic block",
            len(roster),
            span,
            raw,
            "compressed",
            f.stat().st_size,
            "elapsed",
            round(time.monotonic() - t, 2),
            "matched",
            digest1,
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
