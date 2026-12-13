"""A passive, independent reconstruction of the bills from recorded physical events."""

from lab import *

cols = re.search(
    r"enum Column\s*\{([^}]+)\}", (Path(__file__).resolve().parent / "receipts.cc").read_text()
).group(1)
COLUMNS = [token.strip().lower() for token in cols.split(",")][:-1]
K = {k: i for i, k in enumerate(COLUMNS)}
RECHECK = [
    ("charged", "ticks"),
    ("moved", "steps"),
    ("napped", "sleep"),
    ("quiet", "zero"),
    ("fatal", "dead"),
    ("harvest", "food"),
    ("treasure", "bonus"),
    ("penalty", "pain"),
    ("stabs", "wounds"),
    ("metabolic", "basal"),
    ("motor", "motion"),
    ("thought", "think"),
    ("own", "paid"),
    ("grant", "subsidy"),
    ("occupied", "rent"),
    ("divide", "mitosis"),
    ("remove", "pruned"),
    ("sib", "sisters"),
    ("reuse", "waken"),
    ("connected", "join"),
    ("pulses", "calls"),
    ("credit", "pass"),
    ("look", "previews"),
    ("view", "queries"),
    ("revised", "revise"),
    ("known", "future"),
    ("correct", "exact"),
    ("claims", "plates"),
    ("first", "meals"),
    ("shared", "crowd"),
    ("vacant", "depleted"),
    ("writes", "latewrite"),
    ("time_sum", "wait"),
    ("rich_plate", "rich"),
]
I, H = [K[i] for i, _ in RECHECK], [M[h] for _, h in RECHECK]


def audit_binary(tmp):
    result = Path(tmp) / "account.so"
    assert not result.exists()
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-fopenmp",
            "-fPIC",
            "-shared",
            "-O3",
            "-Werror",
            "-Wall",
            "-Wextra",
            "-I",
            str(SRC),
            str(Path(__file__).resolve().parent / "receipts.cc"),
            "-o",
            str(result),
        ],
        check=True,
    )
    return result


@functools.lru_cache(None)
def hook(p):
    f = ct.CDLL(str(Path(p).resolve())).receipts
    f.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 6
    f.restype = ct.c_int
    return f


def receipt(lib, summary, frames, state, flags, stops, width):
    n, p, d = summary.shape
    t = frames.shape[0]
    assert summary.shape == (n, p, 44) and frames.shape == (t, n, p, 64)
    assert t <= 8192 and p in (1, 4, 6) and n * p <= 2**24 and width > 0
    assert stops.ndim == 2 and stops.shape[0] == n and stops.shape[1] > 0
    assert flags.shape == (n, 4)
    assert all(x.flags.c_contiguous and x.dtype == "i4" for x in [summary, frames, flags, stops])
    assert state is None or (
        state.flags.c_contiguous and state.dtype == "u1" and state.shape == (t, n, p, 2040)
    )
    bills = np.empty((n, stops.shape[1], p, len(K)), "i4")
    code = hook(lib)(
        n,
        p,
        t,
        width,
        stops.shape[1],
        frames.ctypes.data,
        state.ctypes.data if state is not None else None,
        summary.ctypes.data,
        flags.ctypes.data,
        stops.ctypes.data,
        bills.ctypes.data,
    )
    if code:
        raise ValueError(("receipt check line", code))
    table = bills.sum(axis=1)
    eq(table[..., I], summary[..., H])
    eq(bills[:, -1, :, K["e1"]], summary[..., M["energy"]])
    eq(bills[:, 0, :, K["r0"]], E0)
    eq(bills[:, 1:, :, K["r0"]], bills[:, :-1, :, K["e1"]])
    eq(table[..., K["even"]].sum(axis=-1), summary[..., M["food"]].sum(axis=-1))
    eq(bills[..., K["even"]].sum(axis=2), bills[..., K["harvest"]].sum(axis=2))
    return bills
