"""Encode compact physical perception tapes with commitment to expected full private state."""

from labc import *
import struct, zlib


def contact(cluster, panel, number, f, pool):
    assert f.ndim == 2 and f.shape[1] == FIELDS and pool.shape == (len(f), POOL)
    personal = f.copy()
    # Keep only observable inputs and controller-produced private diagnostics.
    personal[
        :,
        [
            1,
            6,
            7,
            9,
            31,
            32,
            35,
            62,
            63,
            64,
            65,
            *range(67, 71),
            *range(72, 78),
            84,
            85,
        ],
    ] = 0
    observation = np.ascontiguousarray(
        f[:, [8, 2, 4, 5, 45, 66, *range(52, 60)]], np.int32
    )
    return (
        struct.pack("<BBHI", cluster, panel, number, len(f))
        + bytes.fromhex(sha(personal, pool))
        + observation.tobytes()
    )


def emit(records, path):
    path.write_bytes(
        zlib.compress(
            b"CM2S\1" + struct.pack("<I", len(records)) + b"".join(records), 3
        )
    )


def dev(path, genes):
    run = Runner(build(path))
    pop = genes[:, 0]
    tasks = np.zeros((64, 6), np.int32)
    tasks[:, 0] = 1440000000 + np.arange(64)
    tasks[:, 1] = np.tile([0, 1, 2, 3], 16)
    tasks[:, 5] = -1
    ids = np.repeat(np.arange(16), 4).reshape(-1, 1)
    m, f, b = run(pop, tasks, ids, 3840, True)
    equal(m, run(pop, tasks, ids, 3840))
    emit(
        [contact(i // 4, 254, i % 4, f[:, i, 0], b[:, i, 0]) for i in range(64)],
        path / "dev.z",
    )
