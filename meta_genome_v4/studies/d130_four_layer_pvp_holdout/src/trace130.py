from receipts import *

ROOT = Path(__file__).resolve().parent
head = re.search(r"enum Descriptor\s*\{([^}]+)\}", (ROOT / "trace130.cc").read_text()).group(1)
EXTRA = [v.strip().lower() for v in head.split(",")][:-1]
X = {k: i for i, k in enumerate(EXTRA)}


def compiler(path):
    lib = path / "inspect.so"
    assert not lib.exists()
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-fopenmp",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            str(ROOT / "trace130.cc"),
            "-o",
            str(lib),
        ],
        check=True,
    )
    return lib


@functools.lru_cache(None)
def read_check(lib):
    fn = ct.CDLL(str(Path(lib).resolve())).trace_check
    fn.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 4 + [ct.c_void_p] * 4
    fn.restype = ct.c_int
    return fn


def measures(programs, scores, events, states, w, mods, ends):
    n, p, d = scores.shape
    a, b = programs
    book = receipt(a, scores, events, states, mods, ends, 24)
    assert w.dtype == "u4" and w.flags.c_contiguous and w.shape == (n, 8)
    assert states is not None
    other = np.empty((n, p, ends.shape[1], len(X)), "i4")
    flag = read_check(b)(
        events.ctypes.data,
        states.ctypes.data,
        n,
        p,
        len(events),
        ends.shape[1],
        ends.ctypes.data,
        mods.ctypes.data,
        w.ctypes.data,
        other.ctypes.data,
    )
    if flag:
        raise ValueError(("observation check", flag))
    other = other.transpose(0, 2, 1, 3).copy()
    for q, item in [
        ("pass", "claims"),
        ("major", "rich_plate"),
        ("paid", "first"),
        ("dinner", "harvest"),
        ("hurt", "penalty"),
        ("spend", "moved"),
    ]:
        eq(sum(other[..., X[q + str(i)]] for i in range(1, 5)), book[..., K[item]])
    eq(sum(other[..., X["guide" + str(i)]] for i in range(3)), book[..., K["revised"]])
    assert (other[..., X["taken"]] <= other[..., X["major4"]]).all()
    assert np.all((other[..., X["major4"]] > 0) == (other[..., X["locked_at"]] > 0))
    return book, other
