"""Lossless blocks for replica comparison, causal prefix checks, and offline re-verification.

No worlds, policies, sampling, or selection. A batch contains complete races in increasing time
order, and each row of a trace contains the entire colony, including free cells.
"""

from tape4 import *
import os


def compare_batch(pool, first, second):
    """Direct equality on the original bytes, then portable digests over the original layout."""
    a, f, s = first[:3]
    n, p, _ = a.shape
    assert a.shape == (n, p, 44) and a.dtype == "<i4"
    assert f.shape[1:] == (n, p, 64) and f.dtype == "<i4"
    assert s.shape == (*f.shape[:3], 2040) and s.dtype == "u1"
    return [attest(pool, x, y) for x, y in zip((a, f, s), second[:3], strict=True)]


class Prefix:
    def __init__(self, events, state, until):
        self.t = until
        self.reference = [np.ascontiguousarray(x[:until]).copy() for x in (events, state)]
        self.shape = state.shape
        assert 0 < until <= len(state)

    def compare(self, pool, events, state, before):
        t, n, p, b = self.shape
        assert (
            state.shape == self.shape
            and events.shape == (t, n, p, 64)
            and state.dtype == "u1"
            and events.dtype == "<i4"
        )
        assert before.shape == (n,) and before.dtype == "<i4"
        assert np.all((before > 0) & (before <= self.t))
        # Build disjoint rectangles. Every byte of every seat on [0, before[group])
        # appears exactly once. The last included record is the state before fork.
        divisions = np.unique(before)
        ranges = []
        q = 0
        for hi in divisions:
            stop = int(hi)
            keep = before >= stop
            changes = np.flatnonzero(np.diff(np.r_[False, keep, False]))
            for start, end in changes.reshape(-1, 2):
                ranges.append((q, stop, int(start), int(end)))
            q = stop
        assert sum((z - a) * (y - x) for a, z, x, y in ranges) == int(before.sum())

        def verify(job):
            k, a, z, x, y = job
            width = (256 if k == 0 else 2040) * p
            nbyte = (y - x) * width
            left = self.reference[k]
            right = (events, state)[k]
            assert right.flags.c_contiguous
            old = left.ctypes.data
            new = right.ctypes.data
            if x == 0 and y == n:
                loc = a * nbyte
                if COMPARE(old + loc, new + loc, (z - a) * nbyte):
                    raise ValueError(("prefix mismatch", job))
            else:
                for step in range(a, z):
                    loc = (step * n + x) * width
                    if COMPARE(old + loc, new + loc, nbyte):
                        raise ValueError(("prefix mismatch", job, step))

        jobs = [(k, *bounds) for bounds in ranges for k in [0, 1]]
        list(pool.map(verify, jobs))
        return int(before.sum()) * p


def restore(pool, log, first, last, include_pool=True):
    """Restore a contiguous batch for a checksum. No GPU needed. log remains open."""
    import zstandard as zs

    if not 0 <= first < last <= log.n // log.seats:
        raise ValueError("batch range")
    n = last - first
    p = log.seats
    width = log.t
    field = np.empty((width, n, p, TRACE_WIDTH), "<i4")
    states = np.empty((width, n, p, STATE_WIDTH), "u1") if include_pool else None
    start = first * p
    items = log.rows[start : last * p]
    fd = log.f.fileno()

    def decode(index):
        pos, ls, lt = items[index]
        data = os.pread(fd, ls + (lt if include_pool else 0), pos)
        packet = memoryview(data)
        decoder = zs.ZstdDecompressor()
        g, seat = divmod(index, p)

        def inflate(x, cols):
            if zs.frame_content_size(x) != width * cols:
                raise ValueError("bad compressed payload")
            return np.frombuffer(
                decoder.decompress(x, max_output_size=width * cols, allow_extra_data=False), "u1"
            )

        raw = inflate(packet[:ls], 4 * TRACE_WIDTH)
        field[:, g, seat].view("u1")[:] = raw.reshape(4 * TRACE_WIDTH, width).T
        if include_pool:
            states[:, g, seat] = inflate(packet[ls:], STATE_WIDTH).reshape(width, STATE_WIDTH)

    list(pool.map(decode, range(n * p)))
    return field, states
