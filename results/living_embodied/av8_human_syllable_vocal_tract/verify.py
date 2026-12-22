#!/usr/bin/env python3
"""Independent local C++17 FP64 bit-exact verifier for AV-8 (ZERO GPU usage)."""
import ctypes, csv, json, os, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RES = ROOT / "results"

ARMS = [
    ("A_Static_NoDorsal",        0, 67),
    ("B_Osc4_NoDorsal",          1, 94),
    ("C_Static_Dorsal",          2, 73),
    ("D_Full_AV8_HumanSyllable", 3, 100),
]

METRIC_NAMES = [
    "fitness", "skill_raw",
    "vis_total_cos", "vis_onset_cos", "vis_vowel_cos",
    "vis_id_acc", "onset_id_acc", "word2_cos",
    "unseen_echo_cos", "unseen_onset_cos",
    "ood_amp", "ood_silence", "mean_atp", "active_cols",
]


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    so_path = ROOT / "libav8_verify_cpu.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_av8_cpu.cpp"), "-o", str(so_path)
    ], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.av8_cpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.av8_math_audit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]

    dnas = {}
    for arm_name, arm_id, _ in ARMS:
        dna = np.load(RAW / f"champion_{arm_name}.npy").astype(np.float32)
        dnas[arm_name] = (arm_id, dna)
        out4 = np.zeros(4, dtype=np.float64)
        lib.av8_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                           arm_id, out4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        print(f"[AUDIT] {arm_name:24s} perm48={out4[0]:.2e} odd100k={out4[1]:.2e} "
              f"zero100k={out4[2]:.2e} p99={out4[3]:.4f} ms")
        assert out4[0] < 1e-12, f"perm48 failed: {out4[0]}"
        assert out4[1] == 0.0, f"odd100k failed: {out4[1]}"
        assert out4[2] == 0.0, f"zero100k failed: {out4[2]}"
        assert out4[3] < 0.25, f"p99 latency failed: {out4[3]}"

    rows = list(csv.DictReader(open(RES / "blind_per_seed.csv")))
    max_diff = 0.0
    hash_match = 0
    for r in rows:
        arm_name = r["arm"]
        sd = int(r["seed"])
        arm_id, dna = dnas[arm_name]
        out = np.zeros(14, dtype=np.float64)
        h = ctypes.c_uint64(0)
        lib.av8_cpu_eval(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         arm_id, ctypes.c_uint64(sd),
                         out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                         ctypes.byref(h))
        for i, m in enumerate(METRIC_NAMES):
            max_diff = max(max_diff, abs(out[i] - float(r[m])))
        if f"{int(h.value):016x}" == r["trace_hash"]:
            hash_match += 1
    so_path.unlink(missing_ok=True)
    print(f"[VERIFY] Replayed {len(rows)} FP64 blind lives | hash_match={hash_match}/{len(rows)} | max_diff={max_diff:.3e}")
    assert hash_match == len(rows), "Trace hash mismatch!"
    assert max_diff < 1e-9, f"Numeric mismatch: {max_diff}"
    print("[VERIFY] PASS (EXIT 0)")


if __name__ == "__main__":
    main()
