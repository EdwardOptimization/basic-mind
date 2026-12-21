import numpy as np, ctypes as ct, functools, os, time

base = np.array(
    [
        20,
        1.8,
        1.7,
        0.65,
        0.33,
        0.4,
        0.75,
        0.3,
        0.35,
        0.035,
        0.975,
        1.76,
        0.95,
        0.22,
        0.94,
        0.095,
        0.23,
        0.85,
        0.29,
        0.001,
        0.22,
        0.00022,
        0.16,
        3,
        0.12,
    ]
)


@functools.cache
def env():
    w = np.zeros((16, 16500, 41))
    g = np.empty((8, 2048, 2))
    order = np.zeros((16, 8), np.int32)
    for i in range(16):
        s = 8001 + i % 8
        n = 8 if i < 8 else 6
        D = 3 * n + 14
        r = np.random.default_rng(20000 + s)
        w[i, :, :D] = r.normal(size=(16500, D)) * 0.0005
        w[i, :, D : D + 3] = r.normal(size=(16500, 3)) * 0.2
        w[i, 1500:3000] *= 10
        a, l = np.random.default_rng(s).uniform([-np.pi, 0.6], [np.pi, 1], (2048, 2)).T
        g[i % 8] = np.column_stack((l * np.cos(a), l * np.sin(a)))
        order[i, :n] = np.random.default_rng(40000 + s).permutation(n)
    return w, g, order


def ptr(*args):
    return [ct.c_void_p(a.ctypes.data) for a in args]


def run(params, tasks, duration, details=False, ts=(), lib="./engine.so", streams=None):
    p = np.ascontiguousarray(params, dtype=float).reshape(-1, 25)
    t = np.array(tasks, np.int32)
    m = len(t)
    assert t.shape == (m, 4) and t[:, 3].max() < len(p) and duration <= 330
    w, g, o = env() if streams is None else streams
    rows = np.zeros((m, duration, 12))
    ext = np.zeros((m, 5))
    tr = np.zeros((m, duration), np.uint64)
    ts = np.array(ts, np.int32)
    diag = np.zeros((m, len(ts), 206))
    f = ct.CDLL(lib).simulate
    f.restype = None
    f(
        m,
        int(os.getenv("THREADS", 28)),
        duration,
        int(details),
        *ptr(t, p, w, g, o, rows, ext, tr),
        len(ts),
        *ptr(ts, diag),
    )
    return dict(rows=rows, extra=ext, trace=tr, diag=diag, ts=ts, tasks=t)


if __name__ == "__main__":
    start = time.time()
    a = run(
        base, [(i, j, 0, 0) for j in (0, 3) for i in range(8)], 60, True, [4, 29, 59]
    )
    np.set_printoptions(precision=3, suppress=True)
    r = a["rows"]
    for j in range(0, 16, 8):
        print(r[j : j + 8, 10:30, 0].mean(1), r[j : j + 8, :, 2].min(1))
        print(r[j : j + 8, 10:30].mean((0, 1)))
        print(a["diag"][j, 0, :48].reshape(6, 8), a["diag"][j, 1, 96:108].reshape(3, 4))
    print(time.time() - start)
