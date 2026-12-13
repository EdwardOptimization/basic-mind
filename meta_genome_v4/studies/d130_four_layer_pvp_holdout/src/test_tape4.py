"""No environment inputs. Test against v4 sensor episodes and random bytes."""

from tape4 import *
from concurrent.futures import ThreadPoolExecutor
import tempfile, sys, zstandard as zs


def check(frames, state):
    with tempfile.TemporaryDirectory() as name, ThreadPoolExecutor(max_workers=2) as pool:
        path = Path(name) / "example"
        samples = frames.shape[1]
        with WriteLog(path, len(frames), frames.shape[2]) as out:
            out.append(pool, frames[:, : samples // 2], state[:, : samples // 2])
            out.append(pool, frames[:, samples // 2 :], state[:, samples // 2 :])
        assert attest(pool, frames, frames.copy()) == attest(pool, frames)
        ghost = state.copy()
        ghost[-1, -1, -1, -1] ^= 1
        try:
            attest(pool, state, ghost)
        except ValueError:
            pass
        else:
            raise AssertionError("missed last-byte damage")
        with Log(path) as r:
            for j in range(samples):
                for k in range(frames.shape[2]):
                    f, s = r.get(j, k)
                    assert np.array_equal(f, frames[:, j, k]) and np.array_equal(s, state[:, j, k])
                    assert np.array_equal(r.get(j, k, False), f)
            start, length, p = r.rows[0]
        with path.open("r+b") as t:
            t.seek(start + length + p - 2)
            value = t.read(1)[0]
            t.seek(-1, 1)
            t.write(bytes([value ^ 1]))
        try:
            with Log(path) as r:
                r.get(0)
        except zs.ZstdError:
            pass
        else:
            raise AssertionError("missed corrupted pool")
        print(state.shape, "ok", path.stat().st_size)


if __name__ == "__main__":
    for p in [1, 4, 6]:
        with np.load(Path(sys.argv[1]) / f"sample{p}.npz") as z:
            check(z["tape"][:, :2].copy(), z["pool"])
    r = np.random.default_rng(714)
    check(
        r.integers(-(1 << 31), 1 << 31, (777, 4, 2 * 3, 64), dtype="i4"),
        r.integers(0, 256, (777, 4, 2 * 3, 2040), dtype="u1"),
    )
