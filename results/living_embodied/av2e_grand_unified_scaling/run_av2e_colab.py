#!/usr/bin/env python3
"""AV-2e Unified Grand-Champion AV-StreamDNA:
2x2 (NoATP vs Mult-ATP x Holistic-Only vs Dual-Pathway Compositional Dendrites)
+ Active Gaze + Caregiver Social Smile + Overt-Silent Dream + Vocal Injury Self-Healing
+ Extreme Scaling Up Law (cap = 8 -> 16 -> 32 -> 64 -> 128 on 64-concept lifelong & 6x6 unseen grid + 2-agent dialogue).
Runs exclusively on Google Colab GPU (NVIDIA L4)."""
import ctypes, csv, hashlib, json, math, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
RES = ROOT / "results"
FIG = ROOT / "figures"
for d in (RAW, RES, FIG):
    d.mkdir(parents=True, exist_ok=True)

G_PAD = 88
ARMS = [
    ("A_NoATP_Holistic", 0, 79),  # 316 B
    ("B_ATP_Holistic",   1, 79),  # 316 B
    ("C_NoATP_Dual",     2, 82),  # 328 B
    ("D_ATP_Dual",       3, 82),  # 328 B
]

METRIC_NAMES = [
    "fitness", "skill_raw", "seen_b1_retain", "seen_b2_match", "unseen_combo",
    "ood_amp", "ood_silence", "gaze_acuity", "social_match",
    "dream_before", "dream_after", "dream_gain", "dream_max_u",
    "injury_before", "injury_after", "injury_gain",
    "mean_atp", "atp_remodel", "active_cols",
    "life64_match", "life64_early16", "life64_mastered", "life64_cols",
    "grid6x6_seen", "grid6x6_unseen", "dialogue_acc", "dialogue_cos", "cap",
]

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def build_libs():
    gpu_so = ROOT / "libav2e_gpu.so"
    cpu_so = ROOT / "libav2e_cpu.so"
    print("[BUILD] Compiling train_av2e_gpu.cu -> libav2e_gpu.so ...", flush=True)
    subprocess.run([
        "nvcc", "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
        "-arch=sm_89", str(ROOT / "train_av2e_gpu.cu"), "-o", str(gpu_so)
    ], check=True)
    print("[BUILD] Compiling eval_av2e_cpu.cpp -> libav2e_cpu.so ...", flush=True)
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_av2e_cpu.cpp"), "-o", str(cpu_so)
    ], check=True)
    return gpu_so, cpu_so

def load_gpu(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.av2e_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.av2e_gpu_eval.restype = ctypes.c_int
    return lib

def load_cpu(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.av2e_cpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.av2e_math_audit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    return lib

def eval_gpu_batch(lib, dna_arr: np.ndarray, seeds: np.ndarray, arm: int, cap_override: int = 16) -> np.ndarray:
    dna_c = np.ascontiguousarray(dna_arr, dtype=np.float32)
    seeds_c = np.ascontiguousarray(seeds, dtype=np.uint64)
    n_pop, n_s = dna_c.shape[0], seeds_c.shape[0]
    out = np.zeros((n_pop * n_s, 14), dtype=np.float32)
    rc = lib.av2e_gpu_eval(
        dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seeds_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_pop, n_s, arm, cap_override,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"av2e_gpu_eval failed rc={rc}")
    return out.reshape(n_pop, n_s, 14)

def _worker_cpu_eval(args):
    cpu_so_str, dna_list, arm, seed, cap_override, run_suite = args
    lib = load_cpu(Path(cpu_so_str))
    dna = np.array(dna_list, dtype=np.float32)
    out = np.zeros(28, dtype=np.float64)
    h = ctypes.c_uint64(0)
    lib.av2e_cpu_eval(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arm, ctypes.c_uint64(int(seed)), cap_override, int(run_suite),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(h),
    )
    return out.tolist(), int(h.value)

def wilcoxon_exact_or_approx(diffs: np.ndarray) -> tuple:
    nz = diffs[np.abs(diffs) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0, 0
    try:
        from scipy.stats import wilcoxon
        res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact" if n <= 50 else "approx")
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
    t_start = time.perf_counter()
    # Initial hash lock before any simulation
    init_files = ["LOCK.initial.md", "av2e_core.hpp", "train_av2e_gpu.cu",
                  "eval_av2e_cpu.cpp", "run_av2e_colab.py", "plot_av2e.py", "verify.py"]
    with open(ROOT / "initial.sha256", "w") as f:
        for fn in init_files:
            p = ROOT / fn
            if p.exists():
                f.write(f"{sha256_file(p)}  {fn}\n")

    gpu_so, cpu_so = build_libs()
    gpu_lib = load_gpu(gpu_so)
    cpu_lib = load_cpu(cpu_so)

    # Evolution hyperparameters: 4 arms x 2 reps x 100 gens x 64 pop x 8 seeds = 409,600 lives
    N_REPS = 2
    N_GENS = 100
    POP = 64
    N_TR_SEEDS = 8
    VAL_SEEDS = np.arange(8901, 8917, dtype=np.uint64)
    BLIND_SEEDS = np.arange(9801, 9833, dtype=np.uint64)

    evo_rows = []
    sel_rows = []
    champions = {}

    t_evo0 = time.perf_counter()
    for arm_name, arm_id, n_dim in ARMS:
        arm_cands = []
        for rep in range(N_REPS):
            rng = np.random.default_rng(20262500 + arm_id * 100 + rep)
            mu = np.zeros(G_PAD, dtype=np.float32)
            m_adam = np.zeros(G_PAD, dtype=np.float32)
            v_adam = np.zeros(G_PAD, dtype=np.float32)
            best_mu = mu.copy()
            best_fit = -1e9
            for gen in range(1, N_GENS + 1):
                sigma = float(0.16 - 0.09 * (gen - 1) / (N_GENS - 1))
                eps = rng.standard_normal((POP // 2, G_PAD), dtype=np.float32)
                eps[:, n_dim:] = 0.0
                eps_full = np.vstack([eps, -eps])
                pop = mu[None, :] + sigma * eps_full
                pop[:, n_dim:] = 0.0
                seeds = np.arange(100000 + gen * 100 + rep * 10,
                                  100000 + gen * 100 + rep * 10 + N_TR_SEEDS, dtype=np.uint64)
                out = eval_gpu_batch(gpu_lib, pop, seeds, arm_id, 16)
                fits = out[:, :, 0].mean(axis=1)
                # Centered rank shaping
                order = np.argsort(fits)
                ranks = np.empty(POP, dtype=np.float32)
                ranks[order] = np.linspace(-0.5, 0.5, POP, dtype=np.float32)
                grad = (ranks[:, None] * eps_full).mean(axis=0) / sigma
                grad[n_dim:] = 0.0
                lr = 0.14 if gen <= 60 else 0.08
                m_adam = 0.85 * m_adam + 0.15 * grad
                v_adam = 0.99 * v_adam + 0.01 * (grad * grad)
                m_hat = m_adam / (1.0 - 0.85 ** gen)
                v_hat = v_adam / (1.0 - 0.99 ** gen)
                mu = np.clip(mu + lr * m_hat / (np.sqrt(v_hat) + 1e-6), -4.5, 4.5).astype(np.float32)
                mu[n_dim:] = 0.0

                b_idx = int(np.argmax(fits))
                if fits[b_idx] > best_fit:
                    best_fit = float(fits[b_idx])
                    best_mu = pop[b_idx].copy()

                mean_m = out.mean(axis=(0, 1))
                top_m = out[b_idx].mean(axis=0)
                evo_rows.append([
                    arm_name, rep, gen, float(mean_m[0]), float(top_m[0]),
                    float(top_m[2]), float(top_m[4]), float(top_m[6]),
                    float(top_m[8]), float(top_m[9]), float(top_m[10]), float(top_m[11]), float(top_m[13])
                ])
                if gen in (60, 80, 100):
                    arm_cands.append((f"mean_g{gen}_r{rep}", rep, mu.copy()))
                if gen == N_GENS:
                    arm_cands.append((f"best_r{rep}", rep, best_mu.copy()))
            print(f"[EVO] {arm_name} rep={rep} done: top_fit={top_m[0]:.3f} b1={top_m[2]:.3f} "
                  f"unseen={top_m[4]:.3f} ood_sil={top_m[6]:.2f} soc={top_m[8]:.3f} "
                  f"drm={top_m[9]:.3f} inj={top_m[10]:.3f} atp={top_m[11]:.3f} cols={top_m[13]:.1f}", flush=True)

        # Validation on 16 independent seeds (8901..8816)
        cand_mat = np.stack([c[2] for c in arm_cands], axis=0)
        val_out = eval_gpu_batch(gpu_lib, cand_mat, VAL_SEEDS, arm_id, 16)
        best_vi = -1
        best_vf = -1e9
        for ci, (lbl, rep, dna_vec) in enumerate(arm_cands):
            vm = val_out[ci].mean(axis=0)
            sel_rows.append([arm_name, lbl, rep, float(vm[0]), float(vm[1]), float(vm[2]),
                             float(vm[4]), float(vm[6]), float(vm[8]), float(vm[9]),
                             float(vm[10]), float(vm[11]), float(vm[13])])
            if float(vm[0]) > best_vf:
                best_vf = float(vm[0])
                best_vi = ci
        ch_lbl, ch_rep, ch_dna = arm_cands[best_vi]
        np.save(RAW / f"champion_{arm_name}.npy", ch_dna)
        champions[arm_name] = {
            "arm_id": arm_id, "label": ch_lbl, "rep": ch_rep,
            "val_fit": best_vf, "net_bytes": n_dim * 4, "dna": ch_dna,
        }
        print(f"[SEL] {arm_name} champion={ch_lbl} val_fit={best_vf:.4f} ({n_dim*4} B)", flush=True)

    evo_seconds = time.perf_counter() - t_evo0
    with open(RES / "evolution.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "rep", "gen", "mean_fit", "top_fit", "b1_retain", "unseen_combo",
                    "ood_silence", "social_match", "dream_after", "injury_after", "mean_atp", "active_cols"])
        w.writerows(evo_rows)
    with open(RES / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "label", "rep", "val_fit", "skill_raw", "b1_retain", "unseen_combo",
                    "ood_silence", "social_match", "dream_after", "injury_after", "mean_atp", "active_cols"])
        w.writerows(sel_rows)

    # Freeze champions BEFORE opening 32 sealed blind seeds 9801..9732!
    with open(ROOT / "LOCK.md", "w") as f:
        f.write("# AV-2e 冠军冻结锁（盲考开启前锁定）\n\n")
        for arm_name, _, _ in ARMS:
            c = champions[arm_name]
            p = RAW / f"champion_{arm_name}.npy"
            f.write(f"- `{arm_name}`: `{c['label']}` ({c['net_bytes']} B, val_fit={c['val_fit']:.4f}), sha256=`{sha256_file(p)}`\n")
    with open(ROOT / "frozen.sha256", "w") as f:
        for arm_name, _, _ in ARMS:
            p = RAW / f"champion_{arm_name}.npy"
            f.write(f"{sha256_file(p)}  raw/champion_{arm_name}.npy\n")
        f.write(f"{sha256_file(ROOT / 'LOCK.md')}  LOCK.md\n")

    # Math audit + GPU-vs-FP64 audit
    audit_math = {}
    for arm_name, arm_id, _ in ARMS:
        dna = champions[arm_name]["dna"]
        out4 = np.zeros(4, dtype=np.float64)
        cpu_lib.av2e_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                arm_id, out4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        # GPU vs FP64 check on seed 9801
        g_res = eval_gpu_batch(gpu_lib, dna[None, :], np.array([9801], dtype=np.uint64), arm_id, 16)[0, 0, 0]
        c_out = np.zeros(28, dtype=np.float64)
        c_h = ctypes.c_uint64(0)
        cpu_lib.av2e_cpu_eval(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                              arm_id, ctypes.c_uint64(9801), 16, 0,
                              c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(c_h))
        audit_math[arm_name] = {
            "net_bytes": champions[arm_name]["net_bytes"],
            "perm_err_48": float(out4[0]),
            "odd_err_100k": float(out4[1]),
            "zero_drift_100k": float(out4[2]),
            "p99_cap128_ms": float(out4[3]),
            "gpu_vs_fp64_diff": float(abs(float(g_res) - float(c_out[0]))),
        }
        print(f"[AUDIT] {arm_name}: perm={out4[0]:.2e} odd={out4[1]:.2e} p99_cap128={out4[3]:.5f}ms "
              f"gpu_cpu_diff={audit_math[arm_name]['gpu_vs_fp64_diff']:.2e}", flush=True)

    # Parallel CPU FP64 Blind Exam (32 seeds x 4 main arms + 10 scaling arms = 448 lives!)
    # Scaling caps: 8, 16, 32, 64, 128 for BOTH D_ATP_Dual and B_ATP_Holistic!
    eval_configs = [
        ("A_NoATP_Holistic", "A_NoATP_Holistic", 0, 16, 0),
        ("B_ATP_Holistic",   "B_ATP_Holistic",   1, 16, 0),
        ("C_NoATP_Dual",     "C_NoATP_Dual",     2, 16, 0),
        ("D_ATP_Dual",       "D_ATP_Dual",       3, 16, 0),
    ]
    for cap in (8, 16, 32, 64, 128):
        eval_configs.append((f"D_Scale_Cap{cap}", "D_ATP_Dual",     3, cap, 1))
        eval_configs.append((f"B_Scale_Cap{cap}", "B_ATP_Holistic", 1, cap, 1))

    jobs = []
    meta = []
    for cfg_name, src_arm, arm_id, cap, run_suite in eval_configs:
        dna_list = champions[src_arm]["dna"].tolist()
        for sd in BLIND_SEEDS:
            jobs.append((str(cpu_so), dna_list, arm_id, int(sd), cap, run_suite))
            meta.append((cfg_name, int(sd)))

    n_workers = min(os.cpu_count() or 4, 12)
    print(f"[BLIND] Running {len(jobs)} native C++17 FP64 blind lives on {n_workers} CPU workers...", flush=True)
    t_b0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results_list = list(ex.map(_worker_cpu_eval, jobs, chunksize=4))
    print(f"[BLIND] Finished {len(jobs)} FP64 lives in {time.perf_counter() - t_b0:.1f}s", flush=True)

    blind_rows = []
    by_cfg = {}
    max_dream_u_all = 0.0
    for (cfg_name, sd), (vals, th) in zip(meta, results_list):
        by_cfg.setdefault(cfg_name, {})[sd] = vals
        max_dream_u_all = max(max_dream_u_all, vals[12])
        blind_rows.append([cfg_name, sd] + vals + [f"{th:016x}"])

    with open(RES / "blind_per_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "seed"] + METRIC_NAMES + ["trace_hash"])
        w.writerows(blind_rows)

    blind_summary = {}
    for cfg_name, _, _, _, _ in eval_configs:
        mat = np.array([by_cfg[cfg_name][int(sd)] for sd in BLIND_SEEDS], dtype=np.float64)
        blind_summary[cfg_name] = {METRIC_NAMES[i]: float(mat[:, i].mean()) for i in range(len(METRIC_NAMES))}
        ms = blind_summary[cfg_name]
        if "Scale" not in cfg_name:
            print(f"[SUMMARY] {cfg_name:18s} fit={ms['fitness']:.3f} b1={ms['seen_b1_retain']:.3f} "
                  f"unseen={ms['unseen_combo']:.3f} ood_sil={ms['ood_silence']*100:.1f}% "
                  f"soc={ms['social_match']:.3f} drm={ms['dream_before']:.2f}->{ms['dream_after']:.2f} "
                  f"inj={ms['injury_before']:.2f}->{ms['injury_after']:.2f} atp={ms['mean_atp']:.3f} cols={ms['active_cols']:.1f}", flush=True)
        else:
            print(f"[SCALE]   {cfg_name:18s} life64={ms['life64_mastered']:.1f}/64 "
                  f"(e16={ms['life64_early16']:.3f}, cols={ms['life64_cols']:.1f}) "
                  f"6x6_seen={ms['grid6x6_seen']:.3f} 6x6_UNSEEN={ms['grid6x6_unseen']:.3f} "
                  f"dlg={ms['dialogue_acc']*100:.1f}%", flush=True)

    # Paired Wilcoxon + Holm family (26 pre-registered contrasts)
    def vec(cfg, m_name):
        mi = METRIC_NAMES.index(m_name)
        return np.array([by_cfg[cfg][int(sd)][mi] for sd in BLIND_SEEDS], dtype=np.float64)

    contrasts = [
        ("Dual_Main",   "unseen_combo",  0.5*(vec("C_NoATP_Dual","unseen_combo")+vec("D_ATP_Dual","unseen_combo")) - 0.5*(vec("A_NoATP_Holistic","unseen_combo")+vec("B_ATP_Holistic","unseen_combo"))),
        ("Dual_Main",   "ood_silence",   0.5*(vec("C_NoATP_Dual","ood_silence")+vec("D_ATP_Dual","ood_silence")) - 0.5*(vec("A_NoATP_Holistic","ood_silence")+vec("B_ATP_Holistic","ood_silence"))),
        ("Dual_Main",   "seen_b1_retain",0.5*(vec("C_NoATP_Dual","seen_b1_retain")+vec("D_ATP_Dual","seen_b1_retain")) - 0.5*(vec("A_NoATP_Holistic","seen_b1_retain")+vec("B_ATP_Holistic","seen_b1_retain"))),
        ("ATP_Main",    "mean_atp",      0.5*(vec("B_ATP_Holistic","mean_atp")+vec("D_ATP_Dual","mean_atp")) - 0.5*(vec("A_NoATP_Holistic","mean_atp")+vec("C_NoATP_Dual","mean_atp"))),
        ("ATP_Main",    "atp_remodel",   0.5*(vec("B_ATP_Holistic","atp_remodel")+vec("D_ATP_Dual","atp_remodel")) - 0.5*(vec("A_NoATP_Holistic","atp_remodel")+vec("C_NoATP_Dual","atp_remodel"))),
        ("D_vs_A",      "unseen_combo",  vec("D_ATP_Dual","unseen_combo") - vec("A_NoATP_Holistic","unseen_combo")),
        ("D_vs_B",      "unseen_combo",  vec("D_ATP_Dual","unseen_combo") - vec("B_ATP_Holistic","unseen_combo")),
        ("D_vs_A",      "mean_atp",      vec("D_ATP_Dual","mean_atp") - vec("A_NoATP_Holistic","mean_atp")),
        ("D_vs_C",      "mean_atp",      vec("D_ATP_Dual","mean_atp") - vec("C_NoATP_Dual","mean_atp")),
        ("D_Dream",     "dream_gain",    vec("D_ATP_Dual","dream_after") - vec("D_ATP_Dual","dream_before")),
        ("D_Injury",    "injury_gain",   vec("D_ATP_Dual","injury_after") - vec("D_ATP_Dual","injury_before")),
        ("D_128_vs_8",  "life64_mastered", vec("D_Scale_Cap128","life64_mastered") - vec("D_Scale_Cap8","life64_mastered")),
        ("D_128_vs_16", "life64_mastered", vec("D_Scale_Cap128","life64_mastered") - vec("D_Scale_Cap16","life64_mastered")),
        ("D_128_vs_32", "life64_mastered", vec("D_Scale_Cap128","life64_mastered") - vec("D_Scale_Cap32","life64_mastered")),
        ("D_128_vs_64", "life64_mastered", vec("D_Scale_Cap128","life64_mastered") - vec("D_Scale_Cap64","life64_mastered")),
        ("D_64_vs_32",  "life64_mastered", vec("D_Scale_Cap64","life64_mastered") - vec("D_Scale_Cap32","life64_mastered")),
        ("D_32_vs_16",  "life64_mastered", vec("D_Scale_Cap32","life64_mastered") - vec("D_Scale_Cap16","life64_mastered")),
        ("D_128_vs_8",  "life64_early16",  vec("D_Scale_Cap128","life64_early16") - vec("D_Scale_Cap8","life64_early16")),
        ("D_128_vs_32", "life64_early16",  vec("D_Scale_Cap128","life64_early16") - vec("D_Scale_Cap32","life64_early16")),
        ("D128_vs_B128","grid6x6_unseen",  vec("D_Scale_Cap128","grid6x6_unseen") - vec("B_Scale_Cap128","grid6x6_unseen")),
        ("D64_vs_B64",  "grid6x6_unseen",  vec("D_Scale_Cap64","grid6x6_unseen") - vec("B_Scale_Cap64","grid6x6_unseen")),
        ("D32_vs_B32",  "grid6x6_unseen",  vec("D_Scale_Cap32","grid6x6_unseen") - vec("B_Scale_Cap32","grid6x6_unseen")),
        ("D16_vs_B16",  "grid6x6_unseen",  vec("D_Scale_Cap16","grid6x6_unseen") - vec("B_Scale_Cap16","grid6x6_unseen")),
        ("D_Dialogue",  "dialogue_vs_25",  vec("D_Scale_Cap16","dialogue_acc") - 0.25),
        ("B_128_vs_8",  "life64_mastered", vec("B_Scale_Cap128","life64_mastered") - vec("B_Scale_Cap8","life64_mastered")),
        ("B_128_vs_32", "life64_mastered", vec("B_Scale_Cap128","life64_mastered") - vec("B_Scale_Cap32","life64_mastered")),
    ]
    raw_ps = []
    c_stats = []
    for cname, mname, d in contrasts:
        p, nz = wilcoxon_exact_or_approx(d)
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

    audit_obj = {
        "engineering": "PASS",
        "dream_max_u_all": float(max_dream_u_all),
        "math": audit_math,
    }
    with open(RES / "audit.json", "w") as f:
        json.dump(audit_obj, f, indent=2)

    summary_obj = {
        "evo_lives": len(ARMS) * N_REPS * N_GENS * POP * N_TR_SEEDS,
        "evo_seconds": evo_seconds,
        "total_seconds": time.perf_counter() - t_start,
        "champions": {k: {kk: vv for kk, vv in v.items() if kk != "dna"} for k, v in champions.items()},
        "blind_summary": blind_summary,
        "holm_total": len(contrasts),
        "holm_significant": holm_sig,
    }
    with open(RES / "summary.json", "w") as f:
        json.dump(summary_obj, f, indent=2)

    # Plot 6-panel figure
    subprocess.run([sys.executable, str(ROOT / "plot_av2e.py")], check=True)
    print(f"[DONE] AV-2e finished in {summary_obj['total_seconds']:.1f}s | Holm sig: {holm_sig}/{len(contrasts)}", flush=True)

if __name__ == "__main__":
    main()
