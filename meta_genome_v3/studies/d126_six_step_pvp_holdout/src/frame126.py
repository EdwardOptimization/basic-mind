"""Schedule, ABI and field-by-field comparison for both D126 implementations."""

from forge import *
import platform

PANELS = ("solo_ABA", "solo_ABABABA", "solo_ABC", "pvp_ABA", "pvp_ABABABA", "pvp_ABC", "comfort")
ATTEMPTS = (640, 1408, 640, 640, 1408, 640, 1024)
ROLES = ("v3", "tuned-v3", "v2", "D118", "blank-v3", "sham-v3", "private", "static", "coarse", "repeat")
SOLO = ROLES + ("no_plan", "no_branch", "no_prune", "bill")
MODES = ("full", "no_plan", "no_branch")
COMFORT = ("v3", "no_prune", "complex")
CODES = (0, 1, 2)
S1 = 32768


def team(p):
    return 3 <= p <= 5


def seats(p):
    return 6 if team(p) else 1


def size(p):
    return 1024 if team(p) else 8192


def mix(z):
    z = int(z) & 4294967295
    z = ((z ^ (z >> 16)) * 2146121005) & 4294967295
    z = ((z ^ (z >> 15)) * 2221713035) & 4294967295
    return z ^ (z >> 16)


def stream(seed, i, c):
    return mix(int(seed) + int(i) * 2654435769 + int(c) * 1821285621)


def layout(p):
    if p == 6:
        return [(0, 0, 1, 0), (0, 3, 1, 0), (0, 0, 0, 0)]
    if p <= 2:
        return [(j, 0, 0, 0) for j in range(10)] + [(0, k, 0, 0) for k in (1, 2, 3, 4)]
    lines = []
    for rotation in range(6):
        for op in CODES:
            for seat in range(6):
                k = (seat - rotation) % 6
                lines.append((k, op if k == 0 else 0, 0, seat))
    return lines


def setup(p, ids, attempts=None):
    n = len(ids)
    horizon = ATTEMPTS[p] if attempts is None else attempts
    s = np.zeros((n, len(layout(p)), 12), np.uint32)
    s[:, :, 8:] = np.array(layout(p), np.uint32)
    edges = np.zeros((n, 6), np.int32)
    for j, world in enumerate(ids):
        k = (int(world) * 2654435761 + 0x0B15CAFE) % 2**32
        q = [192 * i + stream(k, i, 505) % 32 for i in range(1, 7)]
        s[j, :, :8] = [
            k,
            p,
            horizon,
            [0, 0, 5, 4][stream(k, 0, 501) % 4],
            stream(k, 0, 502) % 3,
            0,
            stream(k, 0, 503),
            q[0],
        ]
        edges[j] = q
    return s, edges


def synthetic(p, n=4, start=8000, duration=None):
    assert 0 <= start and start + n < 1_000_000
    return setup(p, range(start, start + n), duration)[0]


@lru_cache(None)
def executable(location):
    lib = ct.CDLL(str(Path(location).resolve()))
    f = lib.replay
    f.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 3 + [ct.c_void_p] * 3
    f.restype = ct.c_int
    return f


def run(path, genes, spec, out=None):
    shape = spec.shape[:2]
    groups = seats(int(spec[0, 0, 1]))
    n = int(np.prod(shape))
    assert spec.dtype == np.uint32 and spec.shape == (*shape, 12) and spec.flags.c_contiguous
    assert genes.shape == (10, 304) and genes.dtype == np.int8 and genes.flags.c_contiguous
    ticks = int(spec[0, 0, 2]) * 6
    assert groups in (1, 6) and n % groups == 0 and n > 0 and 0 < ticks < 65535
    assert np.all(spec[..., 2] == ticks // 6) and spec[..., 8].max() < 10
    assert np.all(spec[..., 11] == np.arange(shape[1]) % groups)
    if out is None:
        out = (
            np.empty((*shape, 48), np.int32),
            np.empty((*shape, ticks, 48), np.uint32),
            np.empty((*shape, 968), np.uint8),
        )
    code = executable(path)(
        genes.ctypes.data, spec.ctypes.data, n, groups, ticks, *(z.ctypes.data for z in out)
    )
    if code:
        raise RuntimeError(f"device return {code} for {path}")
    return out


mem = ct.CDLL(None).memcmp
mem.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
mem.restype = ct.c_int


def matching(x, y, label):
    if x.shape != y.shape or x.dtype != y.dtype or not x.flags.c_contiguous or not y.flags.c_contiguous:
        raise ValueError(label)
    if mem(x.ctypes.data, y.ctypes.data, x.nbytes):
        a = x.reshape(-1)
        b = y.reshape(-1)
        for j in range(0, a.size, 2**21):
            bad = np.flatnonzero(a[j : j + 2**21] != b[j : j + 2**21])
            if bad.size:
                k = j + int(bad[0])
                ix = tuple(map(int, np.unravel_index(k, x.shape)))
                raise AssertionError((label, ix, int(a[k]), int(b[k]), "first bad fields", bad[:8].tolist()))
        raise AssertionError("memcmp")


def identical(gpu, scalar, cutpoint):
    for j, label in [(1, "events"), (2, "checkpoint"), (0, "births")]:
        matching(gpu[j], scalar[j], f"{label}/{cutpoint}")


def controls(n=0):
    r = np.random.default_rng(n)
    g = r.integers(-28, 29, size=(10, 304), dtype="i1")
    for a in range(10):
        if a != 2:
            g[a, 200 if a == 3 else 284 :] = 0
        if a not in (2, 3):
            h = g[a, 64:284].reshape(11, 20)
            for k, v in ((0, 20), (1, 8), (4, 6), (5, 12), (9, 8)):
                h[k] = 0
                h[k, 0] = v
    return g


def sample_check(build):
    cpu = build / "independent.so"
    for p in [6, 0, 3, 2, 5, 1, 4]:
        s = synthetic(p, 4, start=8100 + p * 200)
        g = controls(542 + p)
        a = run(build / "gpu.so", g, s)
        b = run(cpu, g, s)
        identical(a, b, p)
        assert not a[0][..., 35].any()
        print("synthetic", p, a[1].shape, a[2][..., 0].sum(), flush=True)


if __name__ == "__main__":
    sample_check(Path(sys.argv[1]).resolve())
METRICS = (
    LABELS
    + (
        "active_pair eligible0 eligible1 eligible2 ate0 ate1 ate2 valid0 valid1 valid2 double_open blocked_final pair_idle stolen stolen_weight productive_miss poison0 poison1 poison2 amount0 amount1 amount2 rounds0 rounds1 rounds2 released nonzero_adjust changed_first changed_second acted_plan acted_change paid_both_locks"
    ).split()
)
WINDOWS = (
    "life pre post before128 final256 stage0 stage1 stage2 stage3 stage4 stage5 stage6 early1 early2 early3 early4 early5 early6"
).split()
assert len(METRICS) == 80 and len(WINDOWS) == 18


@lru_cache(None)
def inspect_abi(path):
    func = ct.CDLL(str(Path(path).resolve())).inspect
    func.argtypes = [ct.c_void_p] + [ct.c_int] * 4 + [ct.c_void_p] * 5
    func.restype = ct.c_int
    return func


def book(path, s, data, raise_on_error=True):
    w, c = s.shape[:2]
    group = seats(int(s[0, 0, 1]))
    length = int(s[0, 0, 2]) * 6
    stats, tape, images = data
    assert s.shape == (w, c, 12) and s.dtype == np.uint32 and c % group == 0 and stats.shape == (w, c, 48)
    assert tape.shape == (w, c, length, 48) and images.shape == (w, c, 968)
    assert stats.dtype == np.int32 and tape.dtype == np.uint32 and images.dtype == np.uint8
    assert all(a.flags.c_contiguous for a in (s, *data))
    records = np.empty((w, c, 18, 80), np.int32)
    error = np.zeros(3, np.int32)
    code = inspect_abi(path)(
        s.ctypes.data, w, c, group, length, *(v.ctypes.data for v in (*data, records, error))
    )
    if not raise_on_error:
        return code, error
    if code:
        line, i, t = map(int, error)
        pos = np.unravel_index(i, (w, c))
        row = tape[pos][min(t, length - 1)]
        src = (HERE / "ledger126.cc").read_text().splitlines()[line - 1]
        raise AssertionError(
            ("ledger", code, line, src.strip(), s[pos].tolist(), i, t, row.tolist(), stats[pos].tolist())
        )
    eq(records[:, :, 0, :48], stats)
    return records
