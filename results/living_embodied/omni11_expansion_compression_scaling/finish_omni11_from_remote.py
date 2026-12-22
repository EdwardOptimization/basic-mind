#!/usr/bin/env python3
"""Local C++17 FP64 32-seed blind exam + ZERO-RETRAIN Hierarchical L1 x L3 Co-Scaling (72 objects) for Omni-11."""
import ctypes, csv, json, subprocess, tarfile
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RES = ROOT / "results"
RAW.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

ARMS = [
    ("A_ExpandOnly_NoCompress",   0, 138),
    ("B_CompressOnly_StarvedCap", 1, 138),
    ("C_Omni11_ExpandCompress",   2, 138),
]
BLIND_SEEDS = list(range(16901, 16933))
# Co-scaling pairs: (l3_cap, l1_cap) — scales BOTH L1 & L3 together with ZERO retraining!
COSCALE_PAIRS = [
    (8, 8),
    (16, 16),
    (32, 24),
    (64, 48),
    (256, 96),
    (4096, 128),
]
METRIC_NAMES = [
    "fitness", "seen_comp_2s", "unseen_comp_2s", "unseen_comp_35s",
    "acc_color_unseen", "acc_shape_unseen", "hops_color", "hops_shape",
    "irr_old_acc", "irr_new_acc", "ood_silence", "unseen_echo_cos",
    "turn_listen_prob", "turn_echo_prob", "social_early_acc", "social_late_acc",
    "cols_fac", "cols_exp", "cols_total", "think_max_u",
]


def build_cpu_lib():
    so_path = ROOT / "libomni11_cpu.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_omni11_cpu.cpp"), "-o", str(so_path),
    ], check=True)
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
    return lib, so_path


def p_wilcoxon_gt(x, y):
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if np.all(np.abs(d) < 1e-12):
        return 1.0
    try:
        return float(wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue)
    except Exception:
        return 1.0


def main():
    bundle = ROOT / "o11_bundle.tar.gz"
    if bundle.exists():
        with tarfile.open(bundle, "r:gz") as tf:
            tf.extractall(ROOT)
        bundle.unlink()

    lib, so_path = build_cpu_lib()
    try:
        per_arm, rows, audits = {}, [], {}
        for arm_name, arm_id, n_dim in ARMS:
            dna = np.ascontiguousarray(np.load(RAW / f"champion_{arm_name}.npy"), dtype=np.float32)
            a5 = np.zeros(5, dtype=np.float64)
            lib.omni11_cpu_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arm_id,
                                 a5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            audits[arm_name] = {
                "perm48_max": float(a5[0]), "odd100k_max": float(a5[1]),
                "zero100k_max": float(a5[2]), "p99_4096_ms": float(a5[3]),
            }
            arr = np.zeros((len(BLIND_SEEDS), 20), dtype=np.float64)
            for si, sd in enumerate(BLIND_SEEDS):
                out20 = np.zeros(20, dtype=np.float64)
                h = ctypes.c_uint64(0)
                lib.omni11_cpu_eval_one(
                    dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arm_id,
                    ctypes.c_uint64(sd), 64,
                    out20.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(h),
                )
                arr[si] = out20
                rows.append([arm_name, sd] + [f"{v:.8f}" for v in out20] + [f"{h.value:016x}"])
            per_arm[arm_name] = arr
            audits[arm_name]["think_max_u"] = float(arr[:, 19].max())
            print(f"[FP64] {arm_name:26s}: fit={arr[:,0].mean():.3f} s2s={arr[:,1].mean()*100:.1f}% "
                  f"u2s={arr[:,2].mean()*100:.1f}% u35s={arr[:,3].mean()*100:.1f}% "
                  f"h=({arr[:,6].mean():.2f}/{arr[:,7].mean():.2f}) | "
                  f"irr=({arr[:,8].mean()*100:.1f}/{arr[:,9].mean()*100:.1f}%) sil={arr[:,10].mean()*100:.0f}% "
                  f"cols={arr[:,16].mean():.1f}+{arr[:,17].mean():.1f}={arr[:,18].mean():.1f}", flush=True)

        with open(RES / "blind_per_seed.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["arm", "seed"] + METRIC_NAMES + ["trace_hash"])
            w.writerows(rows)

        # ZERO-RETRAIN HIERARCHICAL L1 x L3 CO-SCALING (EXACT SAME 552 B C_Omni11 DNA!)
        c_dna = np.ascontiguousarray(np.load(RAW / "champion_C_Omni11_ExpandCompress.npy"), dtype=np.float32)
        sc_rows, sc_by_cap = [], {}
        for l3_c, l1_c in COSCALE_PAIRS:
            s_arr = np.zeros((len(BLIND_SEEDS), 7), dtype=np.float64)
            for si, sd in enumerate(BLIND_SEEDS):
                out7 = np.zeros(7, dtype=np.float64); h = ctypes.c_uint64(0)
                lib.omni11_cpu_coscaling72_one(
                    c_dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 2,
                    ctypes.c_uint64(sd), l3_c, l1_c,
                    out7.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(h),
                )
                s_arr[si] = out7
                sc_rows.append([l3_c, l1_c, sd] + [f"{v:.8f}" for v in out7] + [f"{h.value:016x}"])
            sc_by_cap[l3_c] = s_arr
            print(f"[COSCALE L3={l3_c:4d} x L1={l1_c:3d}]: all72={s_arr[:,0].mean()*100:.1f}% "
                  f"w1_ret={s_arr[:,1].mean()*100:.1f}% w12_2shot={s_arr[:,2].mean()*100:.1f}% "
                  f"w12_4shot={s_arr[:,3].mean()*100:.1f}% l1_u={s_arr[:,4].mean():.1f} l3_u={s_arr[:,5].mean():.1f}", flush=True)

        with open(RES / "coscaling72_per_seed.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["l3_cap", "l1_cap", "seed", "all72_acc", "wave1_retention", "wave12_2shot_acc",
                        "wave12_4shot_acc", "l1_used", "l3_used", "think_max_u", "trace_hash"])
            w.writerows(sc_rows)

        A = per_arm["A_ExpandOnly_NoCompress"]
        B = per_arm["B_CompressOnly_StarvedCap"]
        C = per_arm["C_Omni11_ExpandCompress"]
        ch6 = np.full(len(BLIND_SEEDS), 1.0 / 6.0)
        contrasts = [
            ("C_UnseenComp2s_GtA",              C[:, 2], A[:, 2]),
            ("C_UnseenComp35s_GtA",             C[:, 3], A[:, 3]),
            ("C_UnseenComp2s_GtChance",         C[:, 2], ch6),
            ("C_UnseenComp35s_GtChance",        C[:, 3], ch6),
            ("C_HopsShape_GtColor",             C[:, 7], C[:, 6]),
            ("C_ColsTotal_LtA_Compressed",      A[:, 18], C[:, 18]),  # A uses MORE cols than C!
            ("C_IrrOld_GtStarvedB",             C[:, 8], B[:, 8]),
            ("C_IrrNew_GtStarvedB",             C[:, 9], B[:, 9]),
            ("C_EmergentTurn_EchoGtListen",     C[:, 13], C[:, 12]),
            ("CoScale_All72_4096Gt16",          sc_by_cap[4096][:, 0], sc_by_cap[16][:, 0]),
            ("CoScale_All72_256Gt32",           sc_by_cap[256][:, 0],  sc_by_cap[32][:, 0]),
            ("CoScale_All72_4096Gt64",          sc_by_cap[4096][:, 0], sc_by_cap[64][:, 0]),
            ("CoScale_W12_2Shot_4096Gt16",      sc_by_cap[4096][:, 2], sc_by_cap[16][:, 2]),
            ("CoScale_L3Cols_4096Gt64",         sc_by_cap[4096][:, 5], sc_by_cap[64][:, 5]),
        ]
        raw_ps = []
        for name, x, y in contrasts:
            d = x - y
            raw_ps.append((name, float(x.mean()), float(y.mean()), float(d.mean()),
                           int(np.sum(d > 1e-9)), p_wilcoxon_gt(x, y)))
        order = np.argsort([r[5] for r in raw_ps])
        m_cnt = len(raw_ps)
        p_holm = [0.0] * m_cnt
        rmax = 0.0
        for rank, idx in enumerate(order):
            rmax = max(rmax, min(1.0, raw_ps[idx][5] * (m_cnt - rank)))
            p_holm[idx] = rmax

        holm_rows, n_sig = [], 0
        for i, (name, mx, my, md, wins, praw) in enumerate(raw_ps):
            sig = bool(p_holm[i] < 0.05)
            if sig:
                n_sig += 1
            holm_rows.append([name, f"{mx:.6f}", f"{my:.6f}", f"{md:.6f}", wins, f"{praw:.3e}", f"{p_holm[i]:.3e}", str(sig)])
            print(f"[HOLM] {name:32s}: {mx:.4f} vs {my:.4f} (d={md:+.4f}, w={wins:2d}/32, p_holm={p_holm[i]:.3e}, sig={sig})")

        with open(RES / "paired_holm.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["contrast", "mean_x", "mean_y", "mean_diff", "wins_of_32", "p_raw", "p_holm", "significant"])
            w.writerows(holm_rows)

        summary = {
            "blind_seeds": len(BLIND_SEEDS), "holm_significant": f"{n_sig}/{m_cnt}",
            "arms": {a: {"net_bytes": n_dim * 4, **{k: float(per_arm[a][:, i].mean()) for i, k in enumerate(METRIC_NAMES)}}
                     for a, _, n_dim in ARMS},
            "coscaling72": {
                f"{l3_c}x{l1_c}": {
                    "l3_cap": l3_c, "l1_cap": l1_c,
                    "all72_acc": float(sc_by_cap[l3_c][:, 0].mean()),
                    "wave1_retention": float(sc_by_cap[l3_c][:, 1].mean()),
                    "wave12_2shot_acc": float(sc_by_cap[l3_c][:, 2].mean()),
                    "wave12_4shot_acc": float(sc_by_cap[l3_c][:, 3].mean()),
                    "l1_used": float(sc_by_cap[l3_c][:, 4].mean()),
                    "l3_used": float(sc_by_cap[l3_c][:, 5].mean()),
                } for l3_c, l1_c in COSCALE_PAIRS
            },
        }
        with open(RES / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(RES / "audit.json", "w") as f:
            json.dump(audits, f, indent=2)
        print(f"[DONE] Omni-11 FP64 + CoScaling72 saved! Holm significant: {n_sig}/{m_cnt}")
    finally:
        if so_path.exists():
            so_path.unlink()


if __name__ == "__main__":
    main()
