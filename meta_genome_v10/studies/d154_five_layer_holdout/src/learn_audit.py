"""Wider-integer audit on an existing contact stream. No world state is accepted."""

from lab10 import *
from collections import Counter
import struct, zlib, tempfile
from pathlib import Path


def streams(observer, filename):
    data = zlib.decompress(Path(filename).read_bytes())
    genes = (observer / "v10.i8").read_bytes()
    assert len(genes) == 16 * NGENE and data[:5] == b"M10S\1"
    n = struct.unpack_from("<I", data, 5)[0]
    pos = 9
    for row in range(n):
        cluster, panel, number, steps = struct.unpack_from("<BBHI", data, pos)
        pos += 8
        digest = data[pos : pos + 32]
        pos += 32
        assert 0 <= cluster < 16 and 0 < steps < 65535
        yield (
            cluster,
            panel,
            number,
            steps,
            genes[cluster * NGENE : (cluster + 1) * NGENE],
            data[pos : pos + 20 * steps],
            digest,
        )
        pos += 20 * steps
    assert pos == len(data)


def audit(observer, filename):
    result = Counter()
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp) / "book.so"
        sp.run(
            [
                "g++",
                "-std=c++17",
                "-fPIC",
                "-O2",
                "-shared",
                str(observer / "shadow.cc"),
                str(DIR / "check_td.cc"),
                str(DIR / "trace_values.cc"),
                "-o",
                str(out),
            ],
            check=True,
        )
        lib = ct.CDLL(str(out))
        ptr = ct.c_void_p
        lib.shadow.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ptr, ptr]
        lib.check.argtypes = [ct.c_char_p, ptr, ptr, ct.c_int, ptr, ptr]
        lib.values.argtypes = [ct.c_char_p, ptr, ptr, ct.c_int, ptr]
        for cluster, panel, number, n, d, obs, ref in streams(observer, filename):
            result["streams"] += 1
            result["positions"] += n
            f = np.zeros((n, FIELDS), np.int32)
            state = np.empty((n, POOL), np.uint8)
            scratch = np.zeros((n, 24), np.int32)
            counts = np.zeros(12, np.int64)
            assert lib.shadow(d, obs, n, f.ctypes.data, state.ctypes.data) == 0
            assert sha(f, state) == ref.hex()
            args = (d, f.ctypes.data, state.ctypes.data, n)
            status = lib.check(*args, counts.ctypes.data, scratch.ctypes.data)
            if status:
                raise ValueError(
                    ("book", status, cluster, panel, number, counts.tolist())
                )
            scratch.fill(0)
            status = lib.values(*args, scratch.ctypes.data)
            if status:
                raise ValueError(("pre-action", status, cluster, panel, number))
            live = np.flatnonzero((f[:, 3] > 0) & (f[:, 12] == 0))
            a = f[live, 3] - 1
            pre = scratch[live, a]
            post = scratch[live, a + 12]
            harmed = f[live, 5] < 0
            assert np.all(harmed == (f[live, 55] == 1))
            assert np.all(f[live[harmed], 30] < 0)
            result["live_ticks"] += int(counts[0])
            result["decisions"] += int(counts[1])
            result["tables_checked"] += int(counts[9])
            result["relaxed"] += int((f[:, 54] != 0).sum())
            result["bound_injuries"] += int(harmed.sum())
            result["positive_post_harm"] += int((harmed & (post > 0)).sum())
            result["positive_credit"] += int((harmed & (f[live, 30] > 0)).sum())
            result["harm_increase"] += int((harmed & (post > pre)).sum())
            result["previously_positive_increase"] += int(
                (harmed & (post > pre) & (pre > 0)).sum()
            )
            result["recruited_on_silent_match"] += int(scratch[:, 23].sum())
            result["silent_only_match"] += int(f[:, 53].sum())
            result["protected_bonds"] += int(f[:, 52].sum())
            result["held_writes_denied"] += int(f[:, 51].sum())
            result["accepted_silent_writes"] += int(f[:, 28].sum())
    assert (
        result["streams"]
        and result["tables_checked"] == CAPACITY * result["live_ticks"]
    )
    return dict(**result, differences=0)


CAPACITY = 20
if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True, indent=2
        )
    )
