import numpy as np, ctypes as ct, functools
import os

N=int(os.environ.get("BODY",8))
D=3*N+14
lib=ct.CDLL(f"./native{N}.so")
assert lib.workers() == 24
assert lib.init() == 0


def ptr(x):
    assert x.dtype == np.float64 and x.flags.c_contiguous
    return ct.c_void_p(x.ctypes.data)


@functools.lru_cache(maxsize=6)
def context(seeds, T):
    assert set(seeds) <= set(range(1,25)) | set(range(101,109)) and T in (9250,16500)
    wx = np.empty((len(seeds), T, D+3))
    goals = np.empty((len(seeds), 2048, 2))
    for i, s in enumerate(seeds):
        gen = np.random.default_rng(20000 + s)
        wx[i, :, :D] = gen.normal(size=(T, D)) * 0.0005
        wx[i, :, D:] = gen.normal(size=(T, 3)) * 0.2
        wx[i, 1500:3000] *= 10
        a, l = np.random.default_rng(s).uniform([-np.pi, 0.6], [np.pi, 1], (2048, 2)).T
        goals[i] = np.column_stack((l * np.cos(a), l * np.sin(a)))
    return wx, goals


fields = "healthy_v healthy_awake healthy_diff storm_awake return_ms silent_diff pure_v pure_caps late_v early_v fall torque min_up captures active p99_ms pure_active damage_v nonfinite clock_error all_silent_diff prefix_falls".split()


def decode(z):
    z = np.asarray(z).clip(-4, 4)
    a = np.array(
        [
            0.20,
            0.009,
            0.11,
            0.12,
            5.0,
            -2.95,
            0,
            -2.18,
            -0.35,
            0,
            -3.1,
            0,
            0,
            0.76,
            1.65,
            0.76,
            0.72,
            0.004,
            -0.3,
            0,
            0.15,
            0.009,
            0.015,
            0.005,
        ]
        + [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        + [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        float,
    )
    b = np.array(
        [
            0.14,
            0.24,
            0.35,
            0.2,
            0.10,
            0.09,
            0.25,
            0.42,
            0.65,
            0.45,
            0.5,
            0.6,
            0.55,
            0.33,
            0.33,
            0.4,
            0.4,
            0.72,
            0.7,
            0.7,
            0.45,
            0.65,
            0.7,
            0.7,
        ]
        + [0.4, 0.18, 0.35, 0.35] * 4
        + [0.55, 0.18, 0.38, 0.38]
        + [0.55] * 8
    )
    positive = [0, 1, 2, 4, 5, 13, 14, 15, 16, 17, 20, 21, 22, 23]
    y = a + b * z
    y[..., positive] = a[positive] * np.exp((z * b)[..., positive])
    return y.astype("f")


def weather(seeds, T):
    wx, goals = context(tuple(seeds), T)
    noise = np.stack(
        [
            np.random.default_rng(50000 + s).standard_normal(
                (T, N, 18), dtype=np.float32
            )
            for s in seeds
        ]
    )
    return wx, goals, noise


def run(dna, seeds, mode=0, training=False, trace=False, data=None, cfg=None):
    T, A, E = (9250, 8000, 9000) if training else (16500, 13500, 15000)
    if cfg is None:
        cfg = [[10, 1.0, 1.0]] * len(seeds)
    cfg = np.ascontiguousarray(cfg, dtype="d")
    wx, goals, noise = data or weather(seeds, T)
    dna = np.ascontiguousarray(np.atleast_2d(dna), dtype="d")
    B = len(dna)
    S = len(seeds)
    assert dna.shape == (B, 52) and cfg.shape == (S, 3) and wx.shape == (S, T, D+3)
    assert set(seeds) <= set(range(1,25)) | set(range(101,109)) and set(cfg[:,0]) <= {2,8,10,32,40,128,130}
    if N==6: assert set(cfg[:,0]) <= {2,8,10,32,40}
    out = np.empty((B, S, 22))
    tr = np.empty((B, S, T, 2*N+16)) if trace else None
    lib.batch(
        B,
        S,
        T,
        A,
        E,
        ptr(wx),
        ptr(goals),
        ct.c_void_p(noise.ctypes.data),
        ptr(cfg),
        ptr(dna),
        mode,
        ptr(out),
        ptr(tr) if trace else None,
    )
    assert (
        np.isfinite(out).all()
        and not out[:, :, 18].any()
        and out[:, :, 19].max() < 1e-6
    )
    return (out, tr) if trace else out



def schedule(gen):
    # Rotate the assignment of injury classes across the four seed indices.
    block = (gen-1)%4
    seeds = np.roll(np.arange(4)+1+4*block, (gen-1)//4%4).tolist()
    r=np.random.default_rng(91000+gen)
    cfg=np.ones((4,3))
    cfg[:,0]=[10,10,r.choice([2,8,32,128]),r.choice([130,40])]
    cfg[1,1:]=r.uniform([.85,.8],[1.15,1.2])
    return seeds,cfg

def prefixes():
    a=np.empty((32,3000,2*D+1),'f')
    for i,T in enumerate((9250,16500)):
        w,g=context(tuple(range(1,17)),T)
        lib.prefixes(16,T,ptr(w),ptr(g),ct.c_void_p(a[i*16:].ctypes.data))
    return a

def margins(dna,a):
    g=np.ascontiguousarray(np.atleast_2d(dna), 'd')
    out=np.empty((len(g),32,4))
    lib.margins(len(g),32,ct.c_void_p(a.ctypes.data),ptr(g),ptr(out))
    assert np.isfinite(out).all()
    return out
