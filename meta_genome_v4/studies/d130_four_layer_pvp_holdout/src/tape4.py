"""Lossless little-endian event and full-pool storage and direct array attestation."""

from pathlib import Path
import ctypes as ct
import struct
import hashlib
import numpy as np

COMPARE = ct.CDLL(None).memcmp
COMPARE.restype = ct.c_int
COMPARE.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_size_t)
STRIPE = 4194304
HEADER = struct.Struct("<8sIIQ")
MAGIC = b"MG4LOG01"
INDEX = struct.Struct("<QII")
TRACE_WIDTH = 64
STATE_WIDTH = 2040


def exact(left, right):
    if (
        left.dtype != right.dtype
        or left.shape != right.shape
        or not (left.flags.c_contiguous and right.flags.c_contiguous)
    ):
        raise ValueError("two equal-layout contiguous arrays required")
    if COMPARE(left.ctypes.data, right.ctypes.data, left.nbytes):
        raise ValueError("byte mismatch")


def attest(pool, left, right=None):
    """Compare raw bytes first. Return a deterministic SHA256 over the ordered stripe hashes."""
    if not left.flags.c_contiguous:
        raise ValueError("noncontiguous witness")
    if right is not None and not (
        right.shape == left.shape and right.dtype == left.dtype and right.flags.c_contiguous
    ):
        raise ValueError("incompatible witnesses")
    data = memoryview(left).cast("B")

    def compare(i):
        size = min(STRIPE, left.nbytes - i)
        if right is not None and COMPARE(left.ctypes.data + i, right.ctypes.data + i, size):
            l = np.frombuffer(left, dtype="u1", offset=i, count=size)
            r = np.frombuffer(right, dtype="u1", offset=i, count=size)
            pos = i + int(np.flatnonzero(l != r)[0])
            where = np.unravel_index(pos // left.itemsize, left.shape)
            raise ValueError(("witness byte mismatch", pos, where, left[where], right[where]))
        return hashlib.sha256(data[i : i + size]).digest()

    header = (
        b"MG4-check-v1\0"
        + left.dtype.str.encode("ascii")
        + b"\0"
        + struct.pack("<Q", left.ndim)
        + np.array(left.shape, dtype="<u8").tobytes()
    )
    out = hashlib.sha256(header)
    for h in pool.map(compare, range(0, left.nbytes, STRIPE)):
        out.update(h)
    return out.hexdigest()


class WriteLog:
    """Independently decodable per-life blocks. Arrays are time-major at the ABI boundary."""

    def __init__(self, where, steps, seats):
        self.path = Path(where)
        self.f = self.path.open("xb")
        self.t = steps
        self.seats = seats
        self.f.write(HEADER.pack(MAGIC, steps, seats, 0))
        self.entries = []

    def append(self, threads, events, state):
        import zstandard as zs

        assert events.shape[0] == state.shape[0] == self.t and events.shape[1:-1] == state.shape[1:-1]
        assert (
            events.dtype == "<i4"
            and events.shape[-1] == TRACE_WIDTH
            and state.dtype == "u1"
            and state.shape[-1] == STATE_WIDTH
        )
        assert events.shape[-2] == self.seats
        frames = events.reshape(self.t, -1, TRACE_WIDTH)
        cells = state.reshape(self.t, -1, STATE_WIDTH)

        def single(k):
            codec = zs.ZstdCompressor(level=1, write_checksum=True)
            check = zs.ZstdDecompressor()
            a = np.ascontiguousarray(frames[:, k]).view("u1")
            matrix = np.ascontiguousarray(a.T)
            x = codec.compress(matrix)
            image = np.frombuffer(check.decompress(x), "u1").reshape(matrix.shape)
            exact(a, np.ascontiguousarray(image.T))
            b = np.ascontiguousarray(cells[:, k])
            y = codec.compress(b)
            exact(b, np.frombuffer(check.decompress(y), "u1").reshape(b.shape))
            return x, y

        for x, y in threads.map(single, range(frames.shape[1])):
            self.entries.append((self.f.tell(), len(x), len(y)))
            self.f.write(x)
            self.f.write(y)

    def close(self):
        assert len(self.entries) > 0 and len(self.entries) % self.seats == 0
        for row in self.entries:
            self.f.write(INDEX.pack(*row))
        self.f.seek(0)
        self.f.write(HEADER.pack(MAGIC, self.t, self.seats, len(self.entries)))
        self.f.close()
        with Log(self.path) as f:
            assert f.n == len(self.entries)

    def __enter__(self):
        return self

    def __exit__(self, typ, e, tb):
        if typ is None:
            self.close()
        else:
            self.f.close()


class Log:
    def __init__(self, path):
        self.path = Path(path)
        self.f = self.path.open("rb")
        magic, self.t, self.seats, self.n = HEADER.unpack(self.f.read(HEADER.size))
        if (
            magic != MAGIC
            or self.seats not in (1, 4, 6)
            or self.t not in range(1, 8193)
            or self.n <= 0
            or self.n % self.seats
        ):
            self.f.close()
            raise ValueError("log header")
        end = self.f.seek(0, 2)
        boundary = end - self.n * INDEX.size
        if boundary <= HEADER.size:
            self.f.close()
            raise ValueError("missing data")
        self.f.seek(boundary)
        self.rows = list(INDEX.iter_unpack(self.f.read()))
        pos = HEADER.size
        for offset, e, p in self.rows:
            if offset != pos or not e or not p:
                raise ValueError("invalid index")
            pos += e + p
        if pos != boundary:
            raise ValueError("unaccounted bytes")

    def get(self, group, seat=0, with_state=True):
        import zstandard as zs

        if not 0 <= seat < self.seats or not 0 <= group < self.n // self.seats:
            raise IndexError((group, seat))
        decoder = zs.ZstdDecompressor()
        ofs, e, p = self.rows[group * self.seats + seat]
        self.f.seek(ofs)

        def unpack(n, width):
            b = self.f.read(n)
            if zs.frame_content_size(b) != width * self.t:
                raise ValueError("record length")
            return np.frombuffer(
                decoder.decompress(b, max_output_size=width * self.t, allow_extra_data=False), "u1"
            )

        a = unpack(e, 4 * TRACE_WIDTH).reshape(4 * TRACE_WIDTH, self.t)
        events = np.ascontiguousarray(a.T).view("<i4")
        if not with_state:
            return events
        return events, unpack(p, STATE_WIDTH).reshape(self.t, STATE_WIDTH)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.f.close()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 5:
        raise SystemExit("python tape4.py FILE GROUP SEAT NEW.npz")
    with Log(sys.argv[1]) as archive:
        frames, cells = archive.get(int(sys.argv[2]), int(sys.argv[3]))
    with Path(sys.argv[4]).open("xb") as f:
        np.savez_compressed(f, events=frames, state=cells)
