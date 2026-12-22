#!/usr/bin/env python3
"""Local C++17 FP64 32-seed blind exam + 14-contrast Holm-Bonferroni stats for Omni-9.
STRICTLY CPU-ONLY (ZERO local GPU touch!)."""
import ctypes, csv, json, math, os, subprocess, tarfile
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RES = ROOT / "results"
RAW.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

G_PAD = 140
ARMS = [
    ("A_OpenLoop_Omni8",           0, 132),
    ("B_ClosedLoop_NoInnerVoice",  1, 131),
    ("C_Omni9_InnerCritic_Growth", 2, 134),
]
BLIND_SEEDS = list(range(14901, 14933))  # 32 unseen blind seeds!

METRIC_NAMES = [
    "fitness", "vis_id_acc", "unseen_echo_cos", "ood_silence",
    "turn_listen_prob", "turn_echo_prob", "social_early_acc", "social_late_acc",
    "ring_acc_2s", "ring_acc_35s", "acc_hop0", "acc_hop1", "acc_hop2",
    "hops_d0", "hops_d1", "hops_d2", "cols_grown", "new_obj_dir_acc",
    "new_obj_think_acc", "new_obj_think_hops", "think_max_u", "slow_cols",
]


def build_cpu_lib():
    so_path = ROOT / "libomni9_cpu.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_omni9_cpu.cpp"), "-o", str(so_path),
    ], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.omni9_cpu_eval_one.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.omni9_cpu_audit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    return lib, so_path


def p_wilcoxon_gt(x, y):
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if np.all(np.abs(d) < 1e-12):
        return 1.0
    try:
        res = wilcoxon(d, alternative="greater", zero_method="wilcox")
        return float(res.pvalue)
    except Exception:
        return 1.0


def main():
    bundle = ROOT / "o9_bundle.tar.gz"
    if bundle.exists():
        with tarfile.open(bundle, "r:gz") as tf:
            tf.extractall(ROOT)
        bundle.unlink()

    lib, so_path = build_cpu_lib()
    try:
        per_arm = {}
        rows = []
        audits = {}
        for arm_name, arm_id, n_dim in ARMS:
            dna = np.ascontiguousarray(np.load(RAW / f"champion_{arm_name}.npy"), dtype=np.float32)
            a5 = np.zeros(5, dtype=np.float64)
            lib.omni9_cpu_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arm_id,
                                a5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            audits[arm_name] = {
                "perm48_max": float(a5[0]), "odd100k_max": float(a5[1]),
                "zero100k_max": float(a5[2]), "p99_4096_ms": float(a5[3]),
            }

            arr = np.zeros((len(BLIND_SEEDS), 22), dtype=np.float64)
            hashes = []
            for si, sd in enumerate(BLIND_SEEDS):
                out22 = np.zeros(22, dtype=np.float64)
                h = ctypes.c_uint64(0)
                lib.omni9_cpu_eval_one(
                    dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arm_id,
                    ctypes.c_uint64(sd), 64,
                    out22.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(h),
                )
                arr[si] = out22
                hashes.append(f"{h.value:016x}")
                rows.append([arm_name, sd] + [f"{v:.8f}" for v in out22] + [f"{h.value:016x}"])
            per_arm[arm_name] = arr
            audits[arm_name]["think_max_u"] = float(arr[:, 20].max())
            print(f"[FP64] {arm_name:27s}: fit={arr[:,0].mean():.3f} vis={arr[:,1].mean()*100:.1f}% "
                  f"sil={arr[:,3].mean()*100:.0f}% | r2s={arr[:,8].mean()*100:.1f}% r35s={arr[:,9].mean()*100:.1f}% "
                  f"h=({arr[:,13].mean():.2f}/{arr[:,14].mean():.2f}/{arr[:,15].mean():.2f}) | "
                  f"+c={arr[:,16].mean():.2f} o6d={arr[:,17].mean()*100:.1f}% o6th={arr[:,18].mean()*100:.1f}% "
                  f"thU={arr[:,20].max():.1e}", flush=True)

        with open(RES / "blind_per_seed.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["arm", "seed"] + METRIC_NAMES + ["trace_hash"])
            w.writerows(rows)

        A = per_arm["A_OpenLoop_Omni8"]
        B = per_arm["B_ClosedLoop_NoInnerVoice"]
        C = per_arm["C_Omni9_InnerCritic_Growth"]
        ch3 = np.full(len(BLIND_SEEDS), 1.0 / 3.0)
        z0  = np.zeros(len(BLIND_SEEDS))

        contrasts = [
            ("C_WithinLife_LateGtEarly",        C[:, 7],  C[:, 6]),
            ("C_Ring2s_GtChance",               C[:, 8],  ch3),
            ("C_Ring35s_ZeroShot_GtChance",     C[:, 9],  ch3),
            ("C_Ring2s_GtA",                    C[:, 8],  A[:, 8]),
            ("C_Ring35s_GtA",                   C[:, 9],  A[:, 9]),
            ("C_Ring2s_GtB",                    C[:, 8],  B[:, 8]),
            ("C_Ring35s_GtB",                   C[:, 9],  B[:, 9]),
            ("C_ExactHop_D1GtD0",               C[:, 14], C[:, 13]),
            ("C_ExactHop_D2GtD1",               C[:, 15], C[:, 14]),
            ("C_MidLife_ColsGrown_Gt0",         C[:, 16], z0),
            ("C_NewObj_ZeroShotThink_GtChance", C[:, 18], ch3),
            ("C_NewObj_ZeroShotThink_GtA",      C[:, 18], A[:, 18]),
            ("C_EmergentTurn_EchoGtListen",     C[:, 5],  C[:, 4]),
            ("C_Fitness_GtA",                   C[:, 0],  A[:, 0]),
        ]
        raw_ps = []
        for name, x, y in contrasts:
            diff = x - y
            raw_ps.append((name, float(x.mean()), float(y.mean()), float(diff.mean()),
                           int(np.sum(diff > 1e-9)), p_wilcoxon_gt(x, y)))

        order = np.argsort([r[5] for r in raw_ps])
        m_cnt = len(raw_ps)
        p_holm = [0.0] * m_cnt
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, raw_ps[idx][5] * (m_cnt - rank))
            running_max = max(running_max, val)
            p_holm[idx] = running_max

        holm_rows = []
        n_sig = 0
        for i, (name, mx, my, md, wins, praw) in enumerate(raw_ps):
            sig = bool(p_holm[i] < 0.05)
            if sig:
                n_sig += 1
            holm_rows.append([name, f"{mx:.6f}", f"{my:.6f}", f"{md:.6f}", wins, f"{praw:.3e}", f"{p_holm[i]:.3e}", str(sig)])
            print(f"[HOLM] {name:34s}: {mx:.4f} vs {my:.4f} (d={md:+.4f}, w={wins:2d}/32, p_holm={p_holm[i]:.3e}, sig={sig})")

        with open(RES / "paired_holm.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["contrast", "mean_x", "mean_y", "mean_diff", "wins_of_32", "p_raw", "p_holm", "significant"])
            w.writerows(holm_rows)

        summary = {"blind_seeds": len(BLIND_SEEDS), "holm_significant": f"{n_sig}/{m_cnt}", "arms": {}}
        for arm_name, _, n_dim in ARMS:
            arr = per_arm[arm_name]
            summary["arms"][arm_name] = {
                "net_bytes": n_dim * 4,
                **{k: float(arr[:, i].mean()) for i, k in enumerate(METRIC_NAMES)},
            }
        with open(RES / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(RES / "audit.json", "w") as f:
            json.dump(audits, f, indent=2)
        print(f"[DONE] Omni-9 FP64 summary saved! Holm significant: {n_sig}/{m_cnt}")
    finally:
        if so_path.exists():
            so_path.unlink()


if __name__ == "__main__":
    main()
