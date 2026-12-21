import ctypes
import csv
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from run_av2_colab import AV2ResultF64, sha256_file

def main():
    wd = Path(__file__).resolve().parent
    for hf in ["initial.sha256", "frozen.sha256"]:
        for line in (wd / hf).read_text().splitlines():
            if not line.strip(): continue
            exp, rel = line.split(None, 1)
            assert sha256_file(wd / rel.strip()) == exp, f"Hash mismatch {rel}"
    print("[VERIFY] initial.sha256 & frozen.sha256 PASS")

    with tempfile.TemporaryDirectory() as td:
        so = Path(td) / "libav2_verify.so"
        subprocess.check_call([
            "g++", "-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off",
            "-shared", "-fPIC", "-DAV_USE_DOUBLE", str(wd / "eval_av2_cpu.cpp"), "-o", str(so)
        ])
        lib = ctypes.CDLL(str(so))
        assert lib.av2_cpu_sizeof_result() == ctypes.sizeof(AV2ResultF64)
        champs = {}
        for arm in range(4):
            dna = np.ascontiguousarray(np.load(wd / "raw" / f"champion_arm{arm}.npz")["dna"], dtype=np.float32)
            champs[arm] = dna
            m = (ctypes.c_double * 5)()
            lib.av2_cpu_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_int(arm), m)
            assert m[0] < 1e-12 and m[1] == 0.0 and m[2] == 0.0 and m[3] == 0.0 and m[4] < 0.2
        print("[VERIFY] 48-perm (<1e-12), 100k odd/zero (0.0), overt-silent dream (0.0), p99 (<0.2ms) PASS")

        with open(wd / "results" / "blind_per_seed.csv") as f:
            rec = {(r["arm"], int(r["seed"])): r for r in csv.DictReader(f)}
        seeds = np.arange(9101, 9133, dtype=np.uint64)
        specs = [
            ("A_NoSoc_NoDream", 0, champs[0], 16, 0, 0, 0, 0, 0),
            ("B_NoSoc_Dream",   1, champs[1], 16, 0, 0, 0, 0, 0),
            ("C_Soc_NoDream",   2, champs[2], 16, 0, 0, 0, 0, 0),
            ("D_Soc_Dream",     3, champs[3], 16, 0, 0, 1, 1, 0),
            ("D_NoPlastic",     3, champs[3], 16, 1, 0, 0, 0, 0),
            ("D_NoGaze",        3, champs[3], 16, 0, 1, 0, 0, 0),
            ("D_Cap8_Scale20",  3, champs[3], 8,  0, 0, 1, 0, 0),
            ("D_Cap32_Scale20", 3, champs[3], 32, 0, 0, 1, 0, 0),
            ("D_MutedDialogue", 3, champs[3], 16, 0, 0, 0, 1, 1),
        ]
        n_ok, max_d = 0, 0.0
        for name, arm, dna, cap, frz, fg, sc20, dlg, mdlg in specs:
            out = (AV2ResultF64 * len(seeds))()
            lib.av2_cpu_eval_batch(
                np.repeat(dna[None,:], len(seeds), axis=0).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                np.full(len(seeds), arm, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_int(len(seeds)), ctypes.c_int(1), ctypes.c_int(cap),
                ctypes.c_int(frz), ctypes.c_int(fg), ctypes.c_int(sc20),
                ctypes.c_int(dlg), ctypes.c_int(mdlg), out
            )
            for i, sd in enumerate(seeds):
                r0 = rec[(name, int(sd))]
                assert int(out[i].trace_hash) == int(r0["trace_hash"]), f"Hash mismatch {name} {sd}"
                d = abs(float(out[i].fitness) - float(r0["fitness"]))
                max_d = max(max_d, d)
                assert d < 1e-12
                n_ok += 1
        print(f"[VERIFY] Full native FP64 replay {n_ok}/{n_ok} bit-exact (max_diff={max_d:.2e}) PASS")

    cs = wd / "checksums.sha256"
    if cs.exists():
        for line in cs.read_text().splitlines():
            if not line.strip(): continue
            exp, rel = line.split(None, 1)
            assert sha256_file(wd / rel.strip()) == exp, f"Checksum mismatch {rel}"
        print("[VERIFY] checksums.sha256 PASS")
    print("[VERIFY] ALL CHECKS PASSED (EXIT 0)")

if __name__ == "__main__":
    main()
