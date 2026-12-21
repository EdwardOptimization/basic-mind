import runtime
import ctypes as ct
import subprocess
import numpy as np
from protocol import streams


def build():
    root = runtime.ROOT
    folder = (
        runtime.ROOT.parents[2]
        / ".venvs/gpu_physics/lib/python3.12/site-packages/mujoco"
    )
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            "-I" + str(folder / "include"),
            "cpp_ref.cpp",
            str(folder / "libmujoco.so.4.2.0"),
            "-Wl,-rpath," + str(folder),
            "-o",
            "tmp/ref.so",
        ],
        check=True,
        cwd=root,
    )
    lib = ct.CDLL(str(root / "tmp/ref.so"))
    lib.evaluate.restype = lib.trace.restype = None
    return lib


def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)


def run(lib, g, start, arm=0, clone=0):
    assert start in (8001, 8217) and g.shape == (60,) and g.dtype == np.float32
    c = np.zeros((1, 4, 8, 10))
    for n, fields in [(8, [0, 1, 2]), (6, [3])]:
        x, goals = streams(start, n)
        for f in fields:
            for s in range(8):
                lib.evaluate(
                    f,
                    arm,
                    clone,
                    ptr(g),
                    ptr(x[s]),
                    ptr(goals[s]),
                    ptr(c[0, f, s]),
                    None,
                )
            print("native", start, arm, clone, f, c[0, f].mean(0), flush=True)
    assert (
        np.isfinite(c).all()
        and (
            c[0, :, :, 9] == np.array([1, 1, 0, 1])[:, None] * (96000 + 12000 * clone)
        ).all()
    )
    return c


if __name__ == "__main__":
    lib = build()
    g = np.load(runtime.B2 / "raw/infant_streamdna.npz")["g"]
    for name, clone in [("native_replay", 0), ("native_clone", 1)]:
        np.save("results/" + name, run(lib, g, 8001, clone=clone))
