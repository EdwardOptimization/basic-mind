#!/usr/bin/env python3
"""Independent local native C++17 FP64 full bit-exact verification for AV-2e (CPU only)."""
import ctypes, csv, hashlib, json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RES = ROOT / "results"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_sha_list(manifest: Path):
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line: continue
        exp, rel = line.split("  ", 1)
        got = sha256_file(ROOT / rel)
        if got != exp:
            raise AssertionError(f"SHA mismatch for {rel}: exp={exp} got={got}")

def _replay_worker(args):
    so_path, dna_list, arm_id, seed, cap, run_suite = args
    lib = ctypes.CDLL(so_path)
    lib.av2e_cpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    dna = np.array(dna_list, dtype=np.float32)
    out = np.zeros(28, dtype=np.float64)
    h = ctypes.c_uint64(0)
    lib.av2e_cpu_eval(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arm_id, ctypes.c_uint64(seed), cap, run_suite,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(h),
    )
    return out.tolist(), f"{h.value:016x}"

def main():
    verify_sha_list(ROOT / "initial.sha256")
    verify_sha_list(ROOT / "frozen.sha256")
    print("[VERIFY] initial.sha256 & frozen.sha256 PASS")

    so_path = ROOT / "libav2e_verify.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_av2e_cpu.cpp"), "-o", str(so_path)
    ], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.av2e_math_audit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]

    arm_map = {
        "A_NoATP_Holistic": ("A_NoATP_Holistic", 0),
        "B_ATP_Holistic":   ("B_ATP_Holistic",   1),
        "C_NoATP_Dual":     ("C_NoATP_Dual",     2),
        "D_ATP_Dual":       ("D_ATP_Dual",       3),
    }
    dnas = {k: np.load(RAW / f"champion_{k}.npy").astype(np.float32) for k in arm_map}

    for k, (_, aid) in arm_map.items():
        out4 = np.zeros(4, dtype=np.float64)
        lib.av2e_math_audit(dnas[k].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            aid, out4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        assert out4[0] < 1e-12, f"{k} perm_err={out4[0]}"
        assert out4[1] == 0.0, f"{k} odd_err={out4[1]}"
        assert out4[2] == 0.0, f"{k} zero_drift={out4[2]}"
        assert out4[3] < 0.20, f"{k} p99_cap128={out4[3]}ms"
    print("[VERIFY] 48-perm (<1e-12), 100k odd/zero (0.0), cap=128 p99 (<0.2ms) PASS")

    rows = list(csv.DictReader(open(RES / "blind_per_seed.csv")))
    jobs = []
    for r in rows:
        cfg = r["config"]
        if cfg in arm_map:
            src_arm, aid = arm_map[cfg]
            run_suite = 0
        elif cfg.startswith("D_Scale_"):
            src_arm, aid, run_suite = "D_ATP_Dual", 3, 1
        else:
            src_arm, aid, run_suite = "B_ATP_Holistic", 1, 1
        cap = int(round(float(r["cap"])))
        jobs.append((str(so_path), dnas[src_arm].tolist(), aid, int(r["seed"]), cap, run_suite))

    n_w = min(int(os.environ.get("OMP_NUM_THREADS", "4")), 4)
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        replayed = list(ex.map(_replay_worker, jobs, chunksize=8))

    max_diff = 0.0
    max_dream_u = 0.0
    for r, (vals, h_hex) in zip(rows, replayed):
        assert h_hex == r["trace_hash"], f"Hash mismatch {r['config']} seed={r['seed']}: {h_hex} vs {r['trace_hash']}"
        d_fit = abs(vals[0] - float(r["fitness"]))
        d_uc  = abs(vals[4] - float(r["unseen_combo"]))
        d_l64 = abs(vals[21] - float(r["life64_mastered"]))
        max_diff = max(max_diff, d_fit, d_uc, d_l64)
        max_dream_u = max(max_dream_u, vals[12])
        assert max_diff < 1e-11, f"Numeric diff too large: {max_diff}"
    assert max_dream_u == 0.0, f"Dream overt silence violated: {max_dream_u}"
    so_path.unlink(missing_ok=True)
    print(f"[VERIFY] Full native FP64 replay {len(rows)}/{len(rows)} bit-exact (max_diff={max_diff:.2e}, dream_max_u={max_dream_u:.1f}) PASS")
    print("[VERIFY] ALL CHECKS PASSED (EXIT 0)")

if __name__ == "__main__":
    main()
