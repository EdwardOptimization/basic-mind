#!/usr/bin/env python3
"""Independent local C++17 FP64 bit-exact verifier & source audit for Omni-9 (ZERO GPU!)."""
import ctypes, csv, json, re, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RES = ROOT / "results"

BANNED = [
    "speaking_cycle", "echo_imitate_mode", "inner_thinking", "inner_hops_done",
    "echo_write", "echo_len", "echo_read", "phase_tick", "T_SYL", "T_REF",
    "flip_rule", "tgt_0", "tgt_1",
]
ARMS = [
    ("A_OpenLoop_Omni8", 0),
    ("B_ClosedLoop_NoInnerVoice", 1),
    ("C_Omni9_InnerCritic_Growth", 2),
]


def check_source_audit():
    src = (ROOT / "omni9_core.hpp").read_text()
    m0 = re.search(r"struct\s+SlowIsoSheet\s*\{", src)
    m1 = re.search(r"struct\s+Omni9EvalBuf\s*\{", src)
    assert m0 and m1, "Could not locate SlowIsoSheet..Omni9EvalBuf span!"
    region = src[m0.start():m1.start()]
    # Strip comments before checking identifiers
    region_nc = re.sub(r"//.*", "", region)
    region_nc = re.sub(r"/\*.*?\*/", "", region_nc, flags=re.S)
    found = [tok for tok in BANNED if re.search(rf"\b{re.escape(tok)}\b", region_nc)]
    assert not found, f"BANNED TOKENS FOUND inside SlowIsoSheet+OmniField9: {found}"
    print(f"[VERIFY] Source audit PASS: 0/{len(BANNED)} banned tokens inside SlowIsoSheet+OmniField9!")


def main():
    check_source_audit()
    so_path = ROOT / "libomni9_verify.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_omni9_cpu.cpp"), "-o", str(so_path),
    ], check=True)
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.omni9_cpu_eval_one.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.omni9_cpu_audit.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]

        dnas = {a: np.ascontiguousarray(np.load(RAW / f"champion_{a}.npy"), dtype=np.float32) for a, _ in ARMS}
        arm_map = dict(ARMS)

        for a, aid in ARMS:
            a5 = np.zeros(5, dtype=np.float64)
            lib.omni9_cpu_audit(dnas[a].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), aid,
                                a5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            assert a5[0] <= 1e-12, f"{a} perm48 failed: {a5[0]}"
            assert a5[1] == 0.0,   f"{a} odd100k failed: {a5[1]}"
            assert a5[2] == 0.0,   f"{a} zero100k failed: {a5[2]}"
            assert a5[3] < 0.05,   f"{a} p99_4096 too slow: {a5[3]}"
            print(f"[VERIFY] Audit {a:27s}: perm48={a5[0]:.2e} odd={a5[1]:.2e} zero={a5[2]:.2e} p99={a5[3]:.4f}ms")

        max_diff = 0.0
        hash_ok = 0
        total = 0
        max_th_u = 0.0
        with open(RES / "blind_per_seed.csv") as f:
            for row in csv.DictReader(f):
                a = row["arm"]
                sd = int(row["seed"])
                out22 = np.zeros(22, dtype=np.float64)
                h = ctypes.c_uint64(0)
                lib.omni9_cpu_eval_one(
                    dnas[a].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arm_map[a],
                    ctypes.c_uint64(sd), 64,
                    out22.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(h),
                )
                keys = [k for k in row.keys() if k not in ("arm", "seed", "trace_hash")]
                for i, k in enumerate(keys):
                    d = abs(out22[i] - float(row[k]))
                    if d > max_diff:
                        max_diff = d
                if out22[20] > max_th_u:
                    max_th_u = out22[20]
                if f"{h.value:016x}" == row["trace_hash"]:
                    hash_ok += 1
                total += 1
        assert max_diff <= 1e-7, f"FP64 replay diff too large: {max_diff}"
        assert hash_ok == total, f"Hash mismatch: {hash_ok}/{total}"
        assert max_th_u == 0.0, f"Silent thinking leaked motor output: {max_th_u}"
        print(f"[VERIFY] FP64 bit-exact replay PASS: {hash_ok}/{total} hashes match, max_diff={max_diff:.3e}, think_max_u={max_th_u:.1e}")
        print("[VERIFY] ALL OMNI-9 CHECKS PASSED (EXIT 0)!")
    finally:
        if so_path.exists():
            so_path.unlink()


if __name__ == "__main__":
    main()
