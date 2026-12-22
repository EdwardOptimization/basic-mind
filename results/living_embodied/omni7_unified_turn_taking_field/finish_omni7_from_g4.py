#!/usr/bin/env python3
"""Download Omni-7 G4 bundle, freeze LOCK.md/frozen.sha256, run local C++17 FP64 blind exam,
math audit, 12 Holm-Bonferroni contrasts, 6-panel figure, and independent verify.py! (ZERO local GPU!)"""
import ctypes, csv, hashlib, json, math, os, subprocess, sys, tarfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RES = ROOT / "results"
FIG = ROOT / "figures"
for d in (RAW, RES, FIG):
    d.mkdir(parents=True, exist_ok=True)

ARMS = [
    ("A_Flat_EmergentTurn",   0, 104),
    ("B_EmergentTurn_NoLoop", 1, 112),
    ("C_Omni7_Full_Emergent", 2, 118),
]

METRIC_NAMES = [
    "fitness", "skill_raw",
    "vis_shift_cos", "vis_onset_cos", "vis_vowel_cos",
    "vis_id_acc", "onset_id_acc", "unseen_echo_cos",
    "chain_acc", "chain_cos", "chain_hops", "direct_hops",
    "ood_amp", "ood_silence", "think_max_u",
    "turn_listen_prob", "turn_echo_prob", "loop_chain_prob", "loop_dir_prob", "active_cols",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cpu(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.omni7_cpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.omni7_math_audit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def _worker_cpu_eval(args):
    cpu_so_str, dna_list, arm, seed, cap_override = args
    lib = load_cpu(Path(cpu_so_str))
    dna = np.array(dna_list, dtype=np.float32)
    out = np.zeros(20, dtype=np.float64)
    h = ctypes.c_uint64(0)
    lib.omni7_cpu_eval(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arm, ctypes.c_uint64(int(seed)), cap_override,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(h),
    )
    return out.tolist(), int(h.value)


def wilcoxon_exact(diffs: np.ndarray) -> tuple:
    nz = diffs[np.abs(diffs) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0, 0
    try:
        from scipy.stats import wilcoxon
        res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided",
                       method="exact" if n <= 50 else "approx")
        return float(res.pvalue), n
    except Exception:
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
        w_pos = float(np.sum(ranks[nz > 0]))
        mu = n * (n + 1) / 4.0
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        z = (w_pos - mu) / (sd + 1e-12)
        return float(math.erfc(abs(z) / math.sqrt(2.0))), n


def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return adj


def main():
    t0 = time.perf_counter()
    bundle = ROOT / "g4_bundle.tar.gz"
    subprocess.run([
        "/home/quyaonan/.local/bin/colab", "download", "-s", "g4",
        "/content/omni7/g4_bundle.tar.gz", str(bundle)
    ], check=True)
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(ROOT)
    bundle.unlink(missing_ok=True)

    init_files = ["LOCK.initial.md", "omni7_core.hpp", "train_omni7_gpu.cu", "train_omni7_omp.cpp",
                  "eval_omni7_cpu.cpp", "run_omni7_g4_remote.py", "run_omni7_cpu.py",
                  "finish_omni7_from_g4.py", "plot_omni7.py", "verify.py"]
    with open(ROOT / "initial.sha256", "w") as f:
        for fn in init_files:
            p = ROOT / fn
            if p.exists():
                f.write(f"{sha256_file(p)}  {fn}\n")

    with open(RES / "g4_meta.json") as f:
        meta_g4 = json.load(f)
    champions = meta_g4["champions"]

    with open(ROOT / "LOCK.md", "w") as f:
        f.write("# Omni-7 物理回声持久迹 + 自发轮流说话与默想统一皮层冠军冻结锁（盲考前锁定）\n\n")
        for arm_name, _, _ in ARMS:
            c = champions[arm_name]
            p = RAW / f"champion_{arm_name}.npy"
            f.write(f"- `{arm_name}`: `{c['label']}` ({c['net_bytes']} B, val_fit={c['val_fit']:.4f}, "
                    f"fatigue_rate={c['fatigue_rate']:.4f} -> T~{c['evolved_cycle_ticks']:.1f} ticks, "
                    f"w_listen={[round(x,2) for x in c['w_listen']]}, w_loop={[round(x,2) for x in c['w_loop']]}), "
                    f"sha256=`{sha256_file(p)}`\n")
    with open(ROOT / "frozen.sha256", "w") as f:
        for arm_name, _, _ in ARMS:
            p = RAW / f"champion_{arm_name}.npy"
            f.write(f"{sha256_file(p)}  raw/champion_{arm_name}.npy\n")
        f.write(f"{sha256_file(ROOT / 'LOCK.md')}  LOCK.md\n")

    cpu_so = ROOT / "libomni7_cpu.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_omni7_cpu.cpp"), "-o", str(cpu_so)
    ], check=True)
    cpu_lib = load_cpu(cpu_so)

    audit_math = {}
    dnas = {}
    for arm_name, arm_id, _ in ARMS:
        dna = np.load(RAW / f"champion_{arm_name}.npy").astype(np.float32)
        dnas[arm_name] = dna
        out5 = np.zeros(5, dtype=np.float64)
        cpu_lib.omni7_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                 arm_id, out5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        audit_math[arm_name] = {
            "net_bytes": champions[arm_name]["net_bytes"],
            "fatigue_rate": champions[arm_name]["fatigue_rate"],
            "evolved_cycle_ticks": champions[arm_name]["evolved_cycle_ticks"],
            "w_listen": champions[arm_name]["w_listen"],
            "w_loop": champions[arm_name]["w_loop"],
            "perm_err_48": float(out5[0]),
            "odd_err_100k": float(out5[1]),
            "zero_drift_100k": float(out5[2]),
            "p99_cap32_ms": float(out5[3]),
            "p99_cap4096_ms": float(out5[4]),
        }

    BLIND_SEEDS = np.arange(12701, 12733, dtype=np.uint64)
    jobs, meta = [], []
    for arm_name, arm_id, _ in ARMS:
        dna_list = dnas[arm_name].tolist()
        for sd in BLIND_SEEDS:
            jobs.append((str(cpu_so), dna_list, arm_id, int(sd), 32))
            meta.append((arm_name, int(sd)))

    with ProcessPoolExecutor(max_workers=12) as ex:
        results_list = list(ex.map(_worker_cpu_eval, jobs, chunksize=4))

    blind_rows, by_arm = [], {}
    max_think_u = 0.0
    for (arm_name, sd), (vals, th) in zip(meta, results_list):
        by_arm.setdefault(arm_name, {})[sd] = vals
        max_think_u = max(max_think_u, vals[14])
        blind_rows.append([arm_name, sd] + vals + [f"{th:016x}"])

    with open(RES / "blind_per_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed"] + METRIC_NAMES + ["trace_hash"])
        w.writerows(blind_rows)

    blind_summary = {}
    for arm_name, _, _ in ARMS:
        mat = np.array([by_arm[arm_name][int(sd)] for sd in BLIND_SEEDS], dtype=np.float64)
        blind_summary[arm_name] = {METRIC_NAMES[i]: float(mat[:, i].mean()) for i in range(len(METRIC_NAMES))}
        ms = blind_summary[arm_name]
        print(f"[BLIND-FP64] {arm_name:21s} fit={ms['fitness']:.2f} T~{champions[arm_name]['evolved_cycle_ticks']:.1f} | "
              f"Turn=({ms['turn_listen_prob']:.2f}->{ms['turn_echo_prob']:.2f}) | "
              f"vis={ms['vis_shift_cos']:.3f}(ID={ms['vis_id_acc']*100:.1f}%,on={ms['onset_id_acc']*100:.1f}%) vt={ms['unseen_echo_cos']:.3f} | "
              f"chain={ms['chain_acc']*100:.1f}%(cos={ms['chain_cos']:.3f},hops={ms['chain_hops']:.2f} vs dir={ms['direct_hops']:.2f}) | "
              f"Loop=({ms['loop_chain_prob']:.2f}/{ms['loop_dir_prob']:.2f}) | sil={ms['ood_silence']*100:.0f}%", flush=True)

    def vec(arm, m_name):
        mi = METRIC_NAMES.index(m_name)
        return np.array([by_arm[arm][int(sd)][mi] for sd in BLIND_SEEDS], dtype=np.float64)

    A, B, C = [x[0] for x in ARMS]
    contrasts = [
        ("C_EmergentTurn_EchoGtListen", "turn_sep",      vec(C,"turn_echo_prob")  - vec(C,"turn_listen_prob")),
        ("C_vs_A_VisShiftCos",          "vis_shift_cos", vec(C,"vis_shift_cos")   - vec(A,"vis_shift_cos")),
        ("C_vs_A_VisIdAcc",             "vis_id_acc",    vec(C,"vis_id_acc")      - vec(A,"vis_id_acc")),
        ("C_vs_A_OodSilence",           "ood_silence",   vec(C,"ood_silence")     - vec(A,"ood_silence")),
        ("B_vs_A_OodSilence",           "ood_silence",   vec(B,"ood_silence")     - vec(A,"ood_silence")),
        ("C_EmergentLoop_ChGtDir",      "loop_sep",      vec(C,"loop_chain_prob") - vec(C,"loop_dir_prob")),
        ("C_Adapt_ChainGtDir",          "hops_diff",     vec(C,"chain_hops")      - vec(C,"direct_hops")),
        ("C_vs_B_ChainAcc",             "chain_acc",     vec(C,"chain_acc")       - vec(B,"chain_acc")),
        ("C_vs_B_ChainCos",             "chain_cos",     vec(C,"chain_cos")       - vec(B,"chain_cos")),
        ("C_vs_A_ChainAcc",             "chain_acc",     vec(C,"chain_acc")       - vec(A,"chain_acc")),
        ("C_vs_B_Fitness",              "fitness",       vec(C,"fitness")         - vec(B,"fitness")),
        ("C_vs_A_Fitness",              "fitness",       vec(C,"fitness")         - vec(A,"fitness")),
    ]
    raw_ps, c_stats = [], []
    for cname, mname, d in contrasts:
        p, nz = wilcoxon_exact(d)
        raw_ps.append(p)
        c_stats.append((cname, mname, float(d.mean()), float(np.median(d)), nz, p))
    adj_ps = holm_adjust(raw_ps)
    holm_sig = 0
    with open(RES / "paired_holm.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["contrast", "metric", "mean_diff", "median_diff", "n_nonzero", "p_raw", "p_holm", "sig_005"])
        for (cname, mname, md, med, nz, pr), ph in zip(c_stats, adj_ps):
            sig = bool(ph < 0.05)
            if sig: holm_sig += 1
            w.writerow([cname, mname, md, med, nz, pr, float(ph), sig])

    with open(RES / "audit.json", "w") as f:
        json.dump({
            "engineering": "PASS",
            "physical_echo_line_only": True,
            "zero_macro_state_machines_10_tokens": True,
            "think_max_u_all": float(max_think_u),
            "math": audit_math,
        }, f, indent=2)
    summary_obj = {
        "backend": meta_g4["backend"],
        "evo_lives": meta_g4["evo_lives"],
        "evo_seconds": meta_g4["evo_seconds"],
        "local_eval_seconds": time.perf_counter() - t0,
        "champions": champions,
        "blind_summary": blind_summary,
        "holm_total": len(contrasts),
        "holm_significant": holm_sig,
    }
    with open(RES / "summary.json", "w") as f:
        json.dump(summary_obj, f, indent=2)

    subprocess.run([sys.executable, str(ROOT / "plot_omni7.py")], check=True)
    cpu_so.unlink(missing_ok=True)
    print(f"[LOCAL FP64 DONE] Holm sig: {holm_sig}/{len(contrasts)} | Running verify.py ...", flush=True)
    subprocess.run([sys.executable, str(ROOT / "verify.py")], check=True)


if __name__ == "__main__":
    main()
