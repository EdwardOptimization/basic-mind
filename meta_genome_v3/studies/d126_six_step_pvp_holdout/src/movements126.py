"""Decode the standalone receipt stream. Check every term used in all registered tests."""

from frame126 import *
import zstandard


@lru_cache(None)
def decoder(path):
    f = ct.CDLL(str(path)).decode
    f.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]
    f.restype = ct.c_int
    return f


def read_compact(file, rows):
    w, c = rows.shape[:2]
    length = int(rows[0, 0, 2]) * 6
    raw = zstandard.ZstdDecompressor().decompress(file.read_bytes(), max_output_size=w * c * length * 8)
    return np.frombuffer(raw, "<u4").reshape(w, c, length, 2)


def convert(lib, receipt, deck):
    w, c, length, _ = receipt.shape
    assert receipt.flags.c_contiguous and receipt.dtype == np.uint32
    assert deck.shape == (w, c, 12) and deck.dtype == np.uint32 and deck.flags.c_contiguous
    assert np.all(deck[:, :, 2] == length // 6)
    dest = np.empty((w, c, 34), "i4")
    error = np.zeros(3, "i4")
    err = decoder(lib)(
        receipt.ctypes.data, deck.ctypes.data, w * c, length, dest.ctypes.data, error.ctypes.data
    )
    if err:
        raise ArithmeticError((int(err), error.tolist()))
    return dest


def cross_references(d):
    # The decoder receives no book or event fields. Its result is compared after returning.
    v = d[:, :, 0, :]
    late = d[:, :, 2, :]
    return np.stack(
        [v[..., i] for i in [0, 1, 27, 2, 3, 9, 8, 4, 6, 7, 36, 5, 22]]
        + [late[..., i] for i in [3, 38, 39, 40, 44, 15]]
        + [d[:, :, 3, 22], d[:, :, 4, 22], d[:, :, 4, 5] + d[:, :, 4, 36]]
        + [late[..., i] for i in [9, 7, 8]]
        + [v[..., i] for i in [61, 38, 39, 12, 13, 17]]
        + [late[..., i] for i in [13, 49, 51]],
        axis=-1,
    )


def test(path):
    from exam import BATCH

    for p in (1, 4, 6):
        spec = synthetic(p, BATCH[p], 5000)
        out = path / "b1/raw"
        compressed = read_compact(out / f"p{p}_00_000.ticks.zst", spec)
        result = convert(path / "rebuild.so", compressed, spec)
        with np.load(out / f"p{p}_00.npz") as data:
            eq(result, cross_references(data["records"]))
        print("PASS decoder, synthetic", p, result.shape)


if __name__ == "__main__":
    test(Path(sys.argv[1]))
