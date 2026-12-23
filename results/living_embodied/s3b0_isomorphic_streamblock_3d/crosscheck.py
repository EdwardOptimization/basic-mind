from host import *
import subprocess

subprocess.run(
    [
        "g++",
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-ffp-contract=off",
        "-shared",
        "crosscheck.cpp",
        "-o",
        "cache/crosscheck.so",
    ],
    check=True,
)
cc = ct.CDLL("./cache/crosscheck.so")
cc.compare.restype = ct.c_double
for name, k in zip(bodies, [8, 6]):
    fixture = np.load("raw/" + name + "_fixture.npz")
    f, a, y = [fixture[i] for i in "fay"]
    for n in [32, 64, 128]:
        errors = []
        for arm in range(3):
            dna = np.random.default_rng(1700 + arm).normal(0, 0.28, 152).astype("f")
            dna[20:60] = phi
            errors.append(cc.compare(p(dna), arm, p(f), p(a), p(y), k, n))
        print(name, n, errors)
        assert max(errors) < 1e-12
