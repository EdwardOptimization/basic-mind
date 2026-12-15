"""Integer experiments. No state tapes: traces exist only for bounded comparison batches."""

from pathlib import Path
import numpy as np
import os, ctypes as ct, sys, json, time, subprocess as sp, hashlib

DIR = Path(__file__).resolve().parent
NGENE = 160
POOL = 2044
FIELDS = 144
AXES = [
    "main",
    "sham",
    "unicell",
    "nosynapse",
    "nodiff",
    "singlespine",
    "private",
    "neutral",
    "blank",
    "tuned",
]
MASK = [0, 0, 1, 2, 4, 8, 0, 16, 0, 0]
CANARY = [0, 21, 48, 95]


def put(f, x):
    Path(f).write_text(
        json.dumps(x, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    )


def sha(*args):
    h = hashlib.sha256()
    for a in args:
        if isinstance(a, Path):
            with a.open("rb") as fp:
                for chunk in iter(lambda: fp.read(1 << 20), b""):
                    h.update(chunk)
        else:
            h.update(a if isinstance(a, bytes) else np.ascontiguousarray(a))
    return h.hexdigest()


def setup():
    root, request, out = sys.argv[1:4]
    return (
        Path(root).resolve(),
        json.loads(Path(request).read_text()),
        Path(out).resolve(),
    )


def build(out, device="gpu", deep=False):
    name = "deep" if deep else "train"
    path = out / f"{device}_{name}.so"
    args = ["-O3", "-std=c++17", "-shared", "-o", str(path)]
    if deep:
        args += ["-DDEEP"]
    gpu = device == "gpu"
    if gpu:
        gpuinfo = sp.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        ).splitlines()[0]
        sm = gpuinfo.split(",")[1].strip().replace(".", "")
        cmd = [
            "nvcc",
            "-Xcompiler=-fPIC",
            "-arch=sm_" + sm,
            "-Xptxas=-v",
            "cuda.cu",
        ] + args
    else:
        gpuinfo = "OMP_NUM_THREADS=" + os.environ["OMP_NUM_THREADS"]
        cmd = ["g++", "-march=native", "-fPIC", "-fopenmp", "cpu.cc"] + args
    with (out / f"build_{device}.log").open("w") as log:
        print(gpuinfo, " ".join(cmd), file=log, flush=True)
        sp.run([cmd[0], "--version"], stdout=log, check=True)
        sp.run(cmd, cwd=DIR, stdout=log, stderr=sp.STDOUT, check=True)
    print("built", gpuinfo, flush=True)
    return path


class Runner:
    def __init__(self, lib, size=15):
        self.lib = ct.CDLL(str(lib))
        self.run = self.lib.play
        self.size = size
        p = ct.c_void_p
        self.run.argtypes = [p, p, p] + [ct.c_int] * 4 + [p, p, p]
        self.run.restype = ct.c_int

    def __call__(self, dna, jobs, ids, length, trace=False):
        dna = np.ascontiguousarray(dna, dtype=np.int8)
        jobs = np.ascontiguousarray(jobs, dtype=np.int32)
        ids = np.ascontiguousarray(ids, dtype=np.uint32)
        n, s = ids.shape
        assert (
            jobs.shape == (n, 6)
            and dna.ndim == 2
            and dna.shape[1] == NGENE
            and s in (1, 4, 6)
            and (ids & 65535).max() < len(dna) <= 65536
            and length < 65535
        )
        m = np.zeros((n, s, self.size), np.int32)
        f = np.empty((length, n, s, FIELDS), np.int32) if trace else None
        b = np.empty((length, n, s, POOL), np.uint8) if trace else None
        error = self.run(
            dna.ctypes.data,
            jobs.ctypes.data,
            ids.ctypes.data,
            len(dna),
            n,
            s,
            length,
            m.ctypes.data,
            f.ctypes.data if trace else None,
            b.ctypes.data if trace else None,
        )
        if error:
            raise RuntimeError(("play", error))
        return (m, f, b) if trace else m


def equal(a, b, label=""):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError((label, a.shape, b.shape))
    if not np.array_equal(a, b):
        q = np.unravel_index((a != b).argmax(), a.shape)
        raise ValueError((label, q, a[q], b[q]))


def probe_inputs(seats, n, t, seed=191):
    rng = np.random.default_rng(seed)
    genes = rng.integers(-48, 49, (256, NGENE), dtype=np.int8)
    genes[::2, 0] = 37
    genes[::2, 9] = 28
    genes[::2, 10] = -28
    genes[::2, 12] = -18
    genes[::2, 22] = 32
    genes[::2, 31] = 32
    genes[::2, 92] = -8
    genes[::2, 95] = 35
    jobs = np.zeros((n, 6), np.int32)
    jobs[:, 0] = 2200000000 + seed * 30000 + np.arange(n)
    jobs[:, 1] = rng.integers(0, 5, n)
    jobs[:, 2] = rng.integers(0, 2, n)
    jobs[:, 3] = rng.integers(0, t // 2, n)
    jobs[:, 4] = rng.choice(
        [
            0,
            1,
            2,
            4,
            8,
            16,
            32,
            64,
            256,
            512,
            1024,
            2048,
            4096,
            6144,
            8192,
            16384,
            32768,
            128,
            65536,
            131072,
            262144,
            524288, 1048576, 2097152, 4194304, 32768 | 131072,
            262144 | 131072,
        ],
        n,
    )
    jobs[:, 5] = rng.integers(-1, seats, n)
    ids = rng.integers(0, 256, (n, seats), dtype=np.uint32)
    return genes, jobs, ids
