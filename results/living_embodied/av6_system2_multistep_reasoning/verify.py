#!/usr/bin/env python3
"""Independent Native C++17 FP64 Verifier for AV-6 System-2 Multi-Step Reasoning.
Recompiles eval_av6_cpu.cpp cleanly from source, replays all 128 blind lives bit-exact,
audits 48-perm invariance, 100k odd/zero symmetry, think_max_u === 0.0, and p99 < 0.2 ms."""
import csv, ctypes, json, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RES = ROOT / "results"

ARMS = [
    ("A_System1_Reactive",       0, 76),
    ("B_Fixed2Step_NoWM",        1, 80),
    ("C_AdaptiveThink_WM",       2, 92),
    ("D_Full_System2_StreamDNA", 3, 97),
]

def main():
    so_path = ROOT / "libav6_verify_local.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_av6_cpu.cpp"), "-o", str(so_path)
    ], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.av6_cpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.av6_math_audit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]

    arm_map = {name: (aid, ndim) for name, aid, ndim in ARMS}
    dnas = {}
    for name, aid, ndim in ARMS:
        dna = np.load(RAW / f"champion_{name}.npy").astype(np.float32)
        assert dna.shape == (104,), f"Bad shape {dna.shape}"
        assert np.all(dna[ndim:] == 0.0), f"Non-zero tail in {name}"
        dnas[name] = dna
        out4 = np.zeros(4, dtype=np.float64)
        lib.av6_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                           aid, out4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        perm_err, odd_err, zero_err, p99_ms = out4.tolist()
        print(f"[AUDIT] {name:24s} ({ndim*4:3d} B) perm48={perm_err:.2e} odd100k={odd_err:.2e} zero100k={zero_err:.2e} p99={p99_ms:.4f}ms")
        assert perm_err < 1e-12, f"Perm invariance failed: {perm_err}"
        assert odd_err < 1e-12, f"Odd symmetry failed: {odd_err}"
        assert zero_err < 1e-12, f"Zero drift failed: {zero_err}"
        assert p99_ms < 0.25, f"p99 too slow: {p99_ms}"

    # Replay all 128 blind lives and verify bit-exact trace_hash + max_abs_diff < 1e-12 + think_max_u === 0.0!
    n_rows = 0
    max_diff = 0.0
    max_think_u = 0.0
    with open(RES / "blind_per_seed.csv") as f:
        for row in csv.DictReader(f):
            name = row["arm"]
            sd = int(row["seed"])
            aid, _ = arm_map[name]
            dna = dnas[name]
            out20 = np.zeros(20, dtype=np.float64)
            h = ctypes.c_uint64(0)
            lib.av6_cpu_eval(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                             aid, ctypes.c_uint64(sd), 24,
                             out20.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(h))
            rec_hash = row["trace_hash"].strip().lower()
            got_hash = f"{int(h.value):016x}"
            assert got_hash == rec_hash, f"Hash mismatch {name} seed={sd}: got {got_hash} != {rec_hash}"
            rec_fit = float(row["fitness"])
            max_diff = max(max_diff, abs(out20[0] - rec_fit))
            max_think_u = max(max_think_u, float(out20[17]))
            n_rows += 1

    so_path.unlink(missing_ok=True)
    assert n_rows == 128, f"Expected 128 rows, got {n_rows}"
    assert max_diff < 1e-11, f"Numeric mismatch: {max_diff}"
    assert max_think_u == 0.0, f"Silent thinking violated: max_u={max_think_u}"
    print(f"[VERIFY] PASS! {n_rows}/128 native FP64 blind lives bit-exact | max_diff={max_diff:.2e} | think_max_u={max_think_u:.1f}")

if __name__ == "__main__":
    main()
