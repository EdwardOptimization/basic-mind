"""Meta-Genome v4 wire protocol, deterministic batches and local compilation."""

from pathlib import Path
import subprocess, sys, os, json, re, ctypes as ct, hashlib, time, functools
import numpy as np
from numpy.testing import assert_array_equal as eq

SRC = Path(__file__).resolve().parent
GENES = 304
BYTES = 2040
CAP = 44
E0 = 43200
CAL = 60


def enum(tag):
    s = re.search(r"enum " + tag + r"\s*\{([^}]+)\}", (SRC / "format.h").read_text()).group(1)
    return [v.strip().lower() for v in s.split(",")][:-1]


METRIC = enum("Metric")
FIELD = enum("Field")
M = {n: i for i, n in enumerate(METRIC)}
J = {n: i for i, n in enumerate(FIELD)}
assert len(M) == 44 and len(J) == 64 and __debug__ and sys.byteorder == "little"


def digest(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def fingerprint(x):
    return np.frombuffer(bytes.fromhex(digest(x)), np.uint8)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, d):
    with Path(p).open("x") as f:
        json.dump(d, f, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=1)


def load(p):
    return json.loads(Path(p).read_text())


def pack(p, **d):
    with Path(p).open("xb") as f:
        np.savez_compressed(f, **d)


def npy(p, x):
    with Path(p).open("xb") as f:
        np.save(f, x, allow_pickle=False)


def hardware():
    s = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"], text=True
    )
    n, a = s.strip().splitlines()[0].split(", ")
    return n, a.replace(".", "")


def build(tmp, kind, stem="meadow"):
    out = Path(tmp).resolve() / (kind + ".so")
    assert not out.exists()
    if kind == "gpu":
        cmd = [
            "nvcc",
            "-arch=sm_" + hardware()[1],
            "-Xcompiler=-fPIC",
            "-Xptxas=-v",
            str(SRC / (stem + ".cu")),
        ]
    else:
        assert kind == "scalar"
        cmd = [
            "g++",
            "-fPIC",
            "-fopenmp",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unknown-pragmas",
            str(SRC / (stem + "_ref.cc")),
        ]
    subprocess.run([*cmd, "-std=c++17", "-O3", "-shared", "-o", str(out)], check=True)
    return out


@functools.lru_cache(None)
def bind(p):
    f = ct.CDLL(str(Path(p).resolve())).play
    f.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 4 + [ct.c_void_p] * 3 + [ct.c_int]
    f.restype = ct.c_int
    return f


def run(lib, bank, ids, worlds, span=1024, mods=None, frames=False, every=0):
    n, p = ids.shape
    assert (
        p in (1, 4, 6)
        and 0 < n * p < 2**24
        and 0 < span <= 8192
        and (every == 0 or frames and span % every == 0)
    )
    if mods is None:
        mods = change(n)
    assert worlds.shape == (n, 8) and mods.shape == (n, 4) and bank.shape[1:] == (GENES,)
    assert ids.max() < len(bank) <= 65536 and np.all(worlds[:, 2] > 0)
    assert bank.dtype == "i1" and ids.dtype == "u2" and worlds.dtype == "u4" and mods.dtype == "i4"
    assert all(x.flags.c_contiguous for x in [bank, ids, worlds, mods])
    a = np.empty((n, p, len(M)), dtype="i4")
    f = np.empty((span, n, p, len(J)), dtype="i4") if frames else None
    pool = np.empty((span // every, n, p, BYTES), dtype="u1") if every else None
    fn = bind(lib)
    t = time.perf_counter()
    r = fn(
        bank.ctypes.data,
        ids.ctypes.data,
        worlds.ctypes.data,
        mods.ctypes.data,
        len(bank),
        n,
        p,
        span,
        a.ctypes.data,
        f.ctypes.data if frames else None,
        pool.ctypes.data if every else None,
        every or 1,
    )
    wall = time.perf_counter() - t
    if r:
        raise RuntimeError(("arena error", r))
    assert not a[..., M["bad"]].any()
    return a, f, pool, wall


def change(n, cut=0, when=0, role=-1, private=0):
    return np.tile(np.array([when, cut, role, private], dtype="i4"), (n, 1))


def meadows(base, n, key):
    # Exactly balanced repeats per group of 16. World seeds never chosen by performance.
    assert 300000000 <= base <= 400000000 - n and n % 16 == 0
    rng = np.random.default_rng(key)
    w = np.empty((n, 8), "u4")
    w[:, 0] = np.arange(base, base + n)
    w[:, 1] = np.array(([0, 1, 1, 1] + [2] * 10 + [3, 3]) * (n // 16))
    w[:, 2] = rng.integers(1, 4, n)
    w[:, 3] = rng.integers(10, 24, n)
    w[::8, 3] = 0
    w[:, 4] = rng.integers(2, 4, n)
    w[:, 5] = rng.integers(0, 4, n)
    w[:, 6] = rng.integers(0, 2, n)
    w[:, 7] = rng.integers(0, 4, n)
    return w


def draw(rng, n, scale=9):
    return rng.integers(-scale, scale + 1, (n, GENES), dtype="i1")


def summary(a):
    return {k: round(float(a[..., i].mean()), 4) for i, k in enumerate(METRIC)}
