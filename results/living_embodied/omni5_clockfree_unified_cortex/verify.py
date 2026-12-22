#!/usr/bin/env python3
"""Independent local C++17 FP64 bit-exact verifier + clock-free source audit for Omni-5 (ZERO GPU usage)."""
import ctypes, csv, os, re, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RES = ROOT / "results"

ARMS = [
    ("A_Flat_ClockFree",       0),
    ("B_ClockFreeGo_NoLoop",   1),
    ("C_Omni5_ClockFree_Full", 2),
]

METRIC_NAMES = [
    "fitness", "skill_raw",
    "vis_shift_cos", "vis_onset_cos", "vis_vowel_cos",
    "vis_id_acc", "onset_id_acc", "unseen_echo_cos",
    "chain_acc", "chain_cos", "chain_hops", "direct_hops",
    "ood_amp", "ood_silence", "think_max_u",
    "go_core_prob", "go_ood_prob", "loop_chain_prob", "loop_dir_prob", "active_cols",
]


def audit_clock_free_source():
    src = (ROOT / "omni5_core.hpp").read_text()
    i0 = src.index("struct OmniBrain5 {")
    i1 = src.index("struct Omni5EvalBuf {")
    brain_body = re.sub(r"//.*", "", src[i0:i1])
    assert "phase_tick" not in brain_body, "FAIL: phase_tick code found inside OmniBrain5!"
    assert "T_SYL" not in brain_body, "FAIL: T_SYL code found inside OmniBrain5!"
    assert "if (inner_hops_done" not in brain_body, "FAIL: if(inner_hops_done) hard switch found inside OmniBrain5!"
    print("[CLOCK-FREE & DIVISIVE AUDIT] PASS: 0 phase_tick, 0 T_SYL, 0 if(inner_hops_done) inside OmniBrain5")


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    audit_clock_free_source()

    so_path = ROOT / "libomni5_verify_cpu.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_omni5_cpu.cpp"), "-o", str(so_path)
    ], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.omni5_cpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.omni5_math_audit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]

    dnas = {}
    for arm_name, arm_id in ARMS:
        dna = np.load(RAW / f"champion_{arm_name}.npy").astype(np.float32)
        dnas[arm_name] = (arm_id, dna)
        out5 = np.zeros(5, dtype=np.float64)
        lib.omni5_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                             arm_id, out5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        print(f"[AUDIT] {arm_name:22s} perm48={out5[0]:.2e} odd100k={out5[1]:.2e} "
              f"zero100k={out5[2]:.2e} p99(32)={out5[3]:.4f}ms p99(4096)={out5[4]:.4f}ms")
        assert out5[0] < 1e-12
        assert out5[1] == 0.0
        assert out5[2] == 0.0
        assert out5[4] < 0.25

    rows = list(csv.DictReader(open(RES / "blind_per_seed.csv")))
    max_diff = 0.0; max_think_u = 0.0; hash_match = 0
    for r in rows:
        arm_name = r["arm"]; sd = int(r["seed"])
        arm_id, dna = dnas[arm_name]
        out = np.zeros(20, dtype=np.float64); h = ctypes.c_uint64(0)
        lib.omni5_cpu_eval(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                           arm_id, ctypes.c_uint64(sd), 32,
                           out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                           ctypes.byref(h))
        for i, m in enumerate(METRIC_NAMES):
            max_diff = max(max_diff, abs(out[i] - float(r[m])))
        max_think_u = max(max_think_u, out[14])
        if f"{int(h.value):016x}" == r["trace_hash"]:
            hash_match += 1
    so_path.unlink(missing_ok=True)
    print(f"[VERIFY] Replayed {len(rows)} FP64 blind lives | hash_match={hash_match}/{len(rows)} "
          f"| max_diff={max_diff:.3e} | think_max_u={max_think_u:.3e}")
    assert hash_match == len(rows) and max_diff < 1e-9 and max_think_u == 0.0
    print("[VERIFY] PASS (EXIT 0)")


if __name__ == "__main__":
    main()
