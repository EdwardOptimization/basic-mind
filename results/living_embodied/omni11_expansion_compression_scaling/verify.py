#!/usr/bin/env python3
"""Independent local C++17 FP64 bit-exact verifier & source audit for Omni-11 (ZERO GPU!)."""
import ctypes, csv, re, subprocess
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
    ("A_ExpandOnly_NoCompress", 0),
    ("B_CompressOnly_StarvedCap", 1),
    ("C_Omni11_ExpandCompress", 2),
]


def check_source_audit():
    src = (ROOT / "omni11_core.hpp").read_text()
    m0 = re.search(r"struct\s+SlowIsoSheet\s*\{", src)
    m1 = re.search(r"struct\s+Omni11EvalBuf\s*\{", src)
    assert m0 and m1
    region = re.sub(r"//.*", "", src[m0.start():m1.start()])
    region = re.sub(r"/\*.*?\*/", "", region, flags=re.S)
    found = [tok for tok in BANNED if re.search(rf"\b{re.escape(tok)}\b", region)]
    assert not found, f"BANNED TOKENS FOUND inside SlowIsoSheet+OmniField11: {found}"
    print(f"[VERIFY] Source audit PASS: 0/{len(BANNED)} banned tokens inside SlowIsoSheet+OmniField11!")


def main():
    check_source_audit()
    so_path = ROOT / "libomni11_verify.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_omni11_cpu.cpp"), "-o", str(so_path),
    ], check=True)
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.omni11_cpu_eval_one.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.omni11_cpu_coscaling72_one.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.omni11_cpu_audit.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ]
        dnas = {a: np.ascontiguousarray(np.load(RAW / f"champion_{a}.npy"), dtype=np.float32) for a, _ in ARMS}
        arm_map = dict(ARMS)

        for a, aid in ARMS:
            a5 = np.zeros(5, dtype=np.float64)
            lib.omni11_cpu_audit(dnas[a].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), aid,
                                 a5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            assert a5[0] <= 1e-12 and a5[1] == 0.0 and a5[2] == 0.0 and a5[3] < 0.05
            print(f"[VERIFY] Audit {a:26s}: perm48={a5[0]:.2e} odd={a5[1]:.2e} zero={a5[2]:.2e} p99={a5[3]:.4f}ms")

        max_diff, hash_ok, total, max_th_u = 0.0, 0, 0, 0.0
        with open(RES / "blind_per_seed.csv") as f:
            for row in csv.DictReader(f):
                a, sd = row["arm"], int(row["seed"])
                out20 = np.zeros(20, dtype=np.float64); h = ctypes.c_uint64(0)
                lib.omni11_cpu_eval_one(
                    dnas[a].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arm_map[a],
                    ctypes.c_uint64(sd), 64,
                    out20.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(h),
                )
                keys = [k for k in row.keys() if k not in ("arm", "seed", "trace_hash")]
                for i, k in enumerate(keys):
                    max_diff = max(max_diff, abs(out20[i] - float(row[k])))
                max_th_u = max(max_th_u, out20[19])
                if f"{h.value:016x}" == row["trace_hash"]:
                    hash_ok += 1
                total += 1
        assert max_diff <= 1e-7 and hash_ok == total and max_th_u == 0.0
        print(f"[VERIFY] Blind replay PASS: {hash_ok}/{total} hashes, max_diff={max_diff:.3e}, think_max_u={max_th_u:.1e}")

        s_diff, s_ok, s_tot = 0.0, 0, 0
        c_dna = dnas["C_Omni11_ExpandCompress"]
        with open(RES / "coscaling72_per_seed.csv") as f:
            for row in csv.DictReader(f):
                l3_c, l1_c, sd = int(row["l3_cap"]), int(row["l1_cap"]), int(row["seed"])
                out7 = np.zeros(7, dtype=np.float64); h = ctypes.c_uint64(0)
                lib.omni11_cpu_coscaling72_one(
                    c_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 2,
                    ctypes.c_uint64(sd), l3_c, l1_c,
                    out7.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(h),
                )
                keys = [k for k in row.keys() if k not in ("l3_cap", "l1_cap", "seed", "trace_hash")]
                for i, k in enumerate(keys):
                    s_diff = max(s_diff, abs(out7[i] - float(row[k])))
                if f"{h.value:016x}" == row["trace_hash"]:
                    s_ok += 1
                s_tot += 1
        assert s_diff <= 1e-7 and s_ok == s_tot
        print(f"[VERIFY] CoScaling72 replay PASS: {s_ok}/{s_tot} hashes, max_diff={s_diff:.3e}")
        print("[VERIFY] ALL OMNI-11 CHECKS PASSED (EXIT 0)!")
    finally:
        if so_path.exists():
            so_path.unlink()


if __name__ == "__main__":
    main()
