import ctypes
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

from run_av1_colab import LifeResultF64, ARM_NAMES, exact_auroc, exact_paired_wilcoxon, holm_adjust, sha256_file

def main():
    work_dir = Path(__file__).resolve().parent
    # 1. Verify frozen hashes
    for hfile in ["initial.sha256", "frozen.sha256"]:
        hp = work_dir / hfile
        assert hp.exists(), f"Missing {hfile}"
        for line in hp.read_text().splitlines():
            if not line.strip():
                continue
            expected, rel = line.split(None, 1)
            actual = sha256_file(work_dir / rel.strip())
            assert actual == expected, f"Hash mismatch for {rel}: {actual} != {expected}"
    print("[VERIFY] initial.sha256 & frozen.sha256 PASS")

    # 2. Clean recompile native C++17 FP64 CPU witness into temp dir
    with tempfile.TemporaryDirectory() as td:
        so_path = Path(td) / "libav_verify.so"
        subprocess.check_call([
            "g++", "-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off",
            "-shared", "-fPIC", "-DAV_USE_DOUBLE",
            str(work_dir / "eval_cpu.cpp"), "-o", str(so_path)
        ])
        lib = ctypes.CDLL(str(so_path))
        assert lib.av_cpu_sizeof_result() == ctypes.sizeof(LifeResultF64)

        # 3. Re-run math invariant audit on all 4 frozen champions
        champions = {}
        for arm in range(4):
            z = np.load(work_dir / "raw" / f"champion_arm{arm}.npz")
            dna = np.ascontiguousarray(z["dna"], dtype=np.float32)
            champions[arm] = dna
            m = (ctypes.c_double * 5)()
            lib.av_cpu_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_int(arm), m)
            assert m[0] < 1e-12, f"Arm {arm} perm err {m[0]}"
            assert m[1] == 0.0 and m[2] == 0.0, f"Arm {arm} odd/zero err {m[1]}, {m[2]}"
            assert m[3] == 0.0, f"Arm {arm} rest silence {m[3]}"
            assert m[4] < 0.2, f"Arm {arm} latency {m[4]}ms"
        print("[VERIFY] 48-perm (<1e-12), 100k odd/zero (0.0), rest silence (0.0), p99 (<0.2ms) PASS")

        # 4. Full native FP64 replay of all 256 blind lives & bit-exact trace_hash check
        with open(work_dir / "results" / "blind_per_seed.csv") as f:
            recorded = list(csv.DictReader(f))

        eval_specs = {
            "A_Soft_Fix8":          (0, champions[0], 8,  0, 0),
            "B_Soft_GrowMyelin":    (1, champions[1], 16, 0, 0),
            "C_DivEps0_Fix8":       (2, champions[2], 8,  0, 0),
            "D_DivEps0_GrowMyelin": (3, champions[3], 16, 0, 0),
            "D_NoPlastic":          (3, champions[3], 16, 1, 0),
            "D_ShuffledDemo":       (3, champions[3], 16, 0, 1),
            "B_M32":                (1, champions[1], 32, 0, 0),
            "D_M32":                (3, champions[3], 32, 0, 0),
        }
        blind_seeds = np.arange(8101, 8133, dtype=np.uint64)
        rec_map = {(r["arm"], int(r["seed"])): r for r in recorded}
        max_diff = 0.0
        n_checked = 0
        for name, (arm, dna, cap, frz, shf) in eval_specs.items():
            dnas = np.repeat(dna[None, :], len(blind_seeds), axis=0)
            arms = np.full(len(blind_seeds), arm, dtype=np.int32)
            out = (LifeResultF64 * len(blind_seeds))()
            lib.av_cpu_eval_batch(
                dnas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                arms.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                blind_seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_int(len(blind_seeds)), ctypes.c_int(1), ctypes.c_int(cap),
                ctypes.c_int(frz), ctypes.c_int(shf), out
            )
            for i, sd in enumerate(blind_seeds):
                rec = rec_map[(name, int(sd))]
                assert int(out[i].trace_hash) == int(rec["trace_hash"]), f"Trace hash mismatch {name} {sd}"
                diff = abs(float(out[i].mastered_match) - float(rec["mastered_match"]))
                max_diff = max(max_diff, diff)
                assert diff < 1e-12, f"Metric diff {name} {sd}: {diff}"
                n_checked += 1
        print(f"[VERIFY] Full native FP64 replay {n_checked}/{n_checked} bit-exact (max_diff={max_diff:.2e}) PASS")

    # 5. Check checksums.sha256 if present
    cs = work_dir / "checksums.sha256"
    if cs.exists():
        for line in cs.read_text().splitlines():
            if not line.strip():
                continue
            expected, rel = line.split(None, 1)
            actual = sha256_file(work_dir / rel.strip())
            assert actual == expected, f"Checksum mismatch for {rel}"
        print("[VERIFY] checksums.sha256 PASS")

    print("[VERIFY] ALL CHECKS PASSED (EXIT 0)")

if __name__ == "__main__":
    main()
