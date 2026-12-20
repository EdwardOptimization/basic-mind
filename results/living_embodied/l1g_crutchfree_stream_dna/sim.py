from base import *
import ctypes as ct
from functools import lru_cache

lib = ct.CDLL(str(ROOT / "core.so"))
P = ct.c_void_p
lib.life.argtypes = [P] * 8 + [ct.c_int] * 6 + [P]
lib.kernel.argtypes = [P] + [ct.c_float] * 3
lib.kernel.restype = ct.c_float


@lru_cache(None)
def params():
    return weights()


@lru_cache(40)
def streams(seed, n):
    a, b = weather(seed, n)
    noise = np.random.default_rng(seed + 50000).standard_normal((n, 8))
    g = np.random.default_rng(seed).uniform(size=(n, 2))
    t = g[:, 0] * 2 * np.pi - np.pi
    goals = np.column_stack((np.cos(t), np.sin(t))) * (0.6 + 0.4 * g[:, 1:])
    return a, b, noise, goals


@lru_cache(None)
def native(size):
    if size == 81:
        return lib
    alt = ct.CDLL(str(ROOT / {31: "core_b.so", 37: "core_c.so"}[size]))
    alt.life.argtypes = lib.life.argtypes
    return alt


def life(g, seed, dead=(1, 3), mode=0, train=False):
    assert seed in (range(1, 17) if train else range(101, 105))
    assert not {5, 7}.issubset(dead)
    n, probe, end = (9750, 8000, 9000) if train else (16500, 13500, 15000)
    q = Quad(seed)
    q.reset()
    out = np.empty((n, 50))
    g = np.ascontiguousarray(g, "f")
    assert g.ndim == 1 and len(g) in (31, 37, 81)
    buffers = (
        params(),
        g,
        *streams(seed, n),
    )  # retain every allocation through the native call
    rr = native(len(g)).life(
        q.m._address,
        q.d._address,
        *(a.ctypes.data for a in buffers),
        n,
        3000,
        end,
        probe,
        sum(1 << j for j in dead),
        mode,
        out.ctypes.data,
    )
    assert rr >= 0 and np.isfinite(out).all() and out[:, 8].max() == 0
    return out


def summary(z):
    e = len(z) - 750 if len(z) == 9750 else 15000
    p = 8000 if e == 9000 else 13500
    h = z[:1500]
    d = z[3000:e]
    r = z[e:]
    lag = np.flatnonzero(r[:, 3] > 0)
    return dict(
        healthy=h[:, 0].mean(),
        up=(h[:, 2] > 0.5).mean(),
        updates=(h[:, 4] > 0).mean(),
        storm=int(z[1500:3000, 3].max() > 0),
        initial=d[:1000, 0].mean(),
        early=d[1500:3000, 0].mean(),
        noisy=z[e - 3000 : p, 0].mean(),
        late=d[-3000:, 0].mean(),
        cap=d[-3000:, 1].sum(),
        pure=z[p:e, 0].mean(),
        pcap=z[p:e, 1].sum(),
        rise=d[-3000:, 0].mean() - d[1500:3000, 0].mean(),
        fallen=int(z[:, 2].min() <= 0),
        lag=20 * (int(lag[-1]) + 1) if lag.size else 0,
        forget=int(r[r[:, 3] == 0, 10].sum()),
        restore=r[:, 0].mean(),
        duty=d[:, 3].mean(),
        p99=np.percentile(z[:, 9], 99),
        explore=d[:, 6].mean(),
    )
