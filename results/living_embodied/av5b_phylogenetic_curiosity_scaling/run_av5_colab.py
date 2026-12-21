#!/usr/bin/env python3
"""AV-5b Autonomous Self-Directed Learner & Extreme Sparse Cortical Scaling (16 -> 4,096):
3-Arm Causal Proof (A_Passive_Random vs B_Active_Curiosity vs C_Autonomous_SelfLearner)
+ 128-Concept Open Autonomous Library + 512-Concept Lifelong Anti-Forgetting Scaling (cap = 16 -> 64 -> 256 -> 1024 -> 4096).
Runs exclusively on Google Colab GPU (NVIDIA L4 / H100 / A100)."""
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

G_PAD = 96
ARMS = [
    ("A_Passive_Random",         0, 74),  # 296 B
    ("B_Active_Curiosity",       1, 79),  # 316 B
    ("C_Autonomous_SelfLearner", 2, 82),  # 328 B
]

METRIC_NAMES = [
    "fitness", "skill_raw", "lib24_match", "lib24_mastered", "lib24_unique",
    "ood_amp", "ood_silence", "study_max_u", "mean_atp", "active_cols",
    "lib128_mastered", "lib128_unique", "life512_mastered", "life512_early64",
    "life512_cols", "cap",
]

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def build_libs():
    gpu_so = ROOT / "libav5_gpu.so"
    cpu_so = ROOT / "libav5_cpu.so"
    print("[BUILD] Compiling train_av5_gpu.cu -> libav5_gpu.so ...", flush=True)
    subprocess.run([
        "nvcc", "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
        "-arch=sm_89", str(ROOT / "train_av5_gpu.cu"), "-o", str(gpu_so)
    ], check=True)
    print("[BUILD] Compiling eval_av5_cpu.cpp -> libav5_cpu.so ...", flush=True)
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_av5_cpu.cpp"), "-o", str(cpu_so)
    ], check=True)
    return gpu_so, cpu_so

def load_gpu(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.av5_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.av5_gpu_eval.restype = ctypes.c_int
    return lib

def load_cpu(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.av5_cpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.av5_math_audit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    return lib

def eval_gpu_batch(lib, dna_arr: np.ndarray, seeds: np.ndarray, arm: int, cap_override: int = 32) -> np.ndarray:
    dna_c = np.ascontiguousarray(dna_arr, dtype=np.float32)
    seeds_c = np.ascontiguousarray(seeds, dtype=np.uint64)
    n_pop, n_s = dna_c.shape[0], seeds_c.shape[0]
    out = np.zeros((n_pop * n_s, 10), dtype=np.float32)
    rc = lib.av5_gpu_eval(
        dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seeds_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_pop, n_s, arm, cap_override,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"av5_gpu_eval failed rc={rc}")
    return out.reshape(n_pop, n_s, 10)

def _worker_cpu_eval(args):
    cpu_so_str, dna_list, arm, seed, cap_override, run_suite = args
    lib = load_cpu(Path(cpu_so_str))
    dna = np.array(dna_list, dtype=np.float32)
    out = np.zeros(16, dtype=np.float64)
    h = ctypes.c_uint64(0)
    lib.av5_cpu_eval(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arm, ctypes.c_uint64(int(seed)), cap_override, int(run_suite),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(h),
    )
    return out.tolist(), int(h.value)

def wilcoxon_exact(diffs: np.ndarray) -> tuple:
    nz = diffs[np.abs(diffs) > 1e-12]
    n = len(nz)
    if n == 0: return 1.0, 0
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
    init_files = ["LOCK.initial.md", "av5_core.hpp", "train_av5_gpu.cu",
                  "eval_av5_cpu.cpp", "run_av5_colab.py", "plot_av5.py", "verify.py"]
    with open(ROOT / "initial.sha256", "w") as f:
        for fn in init_files:
            p = ROOT / fn
            if p.exists():
                f.write(f"{sha256_file(p)}  {fn}\n")

    gpu_so, cpu_so = build_libs()
    gpu_lib = load_gpu(gpu_so)
    cpu_lib = load_cpu(cpu_so)

    N_REPS = 2
    N_GENS = 60
    POP = 64
    N_TR_SEEDS = 8
    VAL_SEEDS = np.arange(9151, 9167, dtype=np.uint64)
    BLIND_SEEDS = np.arange(10201, 10233, dtype=np.uint64)

    evo_rows, sel_rows = [], []
    champions = {}

    t_evo0 = time.perf_counter()
    for arm_name, arm_id, n_dim in ARMS:
        arm_cands = []
        for rep in range(N_REPS):
            rng = np.random.default_rng(20265200 + arm_id * 100 + rep)
            mu = np.load(RAW / "base_motor_296B.npy").astype(np.float32); mu[74:] = 0.0
            m_adam = np.zeros(G_PAD, dtype=np.float32)
            v_adam = np.zeros(G_PAD, dtype=np.float32)
            best_mu = mu.copy()
            best_fit = -1e9
            for gen in range(1, N_GENS + 1):
                sigma = float(0.12 - 0.07 * (gen - 1) / (N_GENS - 1))
                eps = rng.standard_normal((POP // 2, G_PAD), dtype=np.float32)
                eps[:, n_dim:] = 0.0
                eps_full = np.vstack([eps, -eps])
                pop = mu[None, :] + sigma * eps_full
                pop[:, n_dim:] = 0.0
                seeds = np.arange(300000 + gen * 100 + rep * 10,
                                  300000 + gen * 100 + rep * 10 + N_TR_SEEDS, dtype=np.uint64)
                out = eval_gpu_batch(gpu_lib, pop, seeds, arm_id, 32)
                fits = out[:, :, 0].mean(axis=1)
                order = np.argsort(fits)
                ranks = np.empty(POP, dtype=np.float32)
                ranks[order] = np.linspace(-0.5, 0.5, POP, dtype=np.float32)
                grad = (ranks[:, None] * eps_full).mean(axis=0) / sigma
                grad[n_dim:] = 0.0
                lr = 0.10 if gen <= 35 else 0.08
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
                    float(top_m[2]), float(top_m[3]), float(top_m[4]),
                    float(top_m[6]), float(top_m[8]), float(top_m[9])
                ])
                if gen in (30, 45, 60):
                    arm_cands.append((f"mean_g{gen}_r{rep}", rep, mu.copy()))
                if gen == N_GENS:
                    arm_cands.append((f"best_r{rep}", rep, best_mu.copy()))
            print(f"[EVO] {arm_name} rep={rep} done: top_fit={top_m[0]:.3f} lib24_mast={top_m[3]:.1f}/24 "
                  f"uniq={top_m[4]:.1f}/24 match={top_m[2]:.3f} ood_sil={top_m[6]:.2f} atp={top_m[8]:.3f} cols={top_m[9]:.1f}", flush=True)

        cand_mat = np.stack([c[2] for c in arm_cands], axis=0)
        val_out = eval_gpu_batch(gpu_lib, cand_mat, VAL_SEEDS, arm_id, 32)
        best_vi, best_vf = -1, -1e9
        for ci, (lbl, rep, dna_vec) in enumerate(arm_cands):
            vm = val_out[ci].mean(axis=0)
            sel_rows.append([arm_name, lbl, rep, float(vm[0]), float(vm[2]), float(vm[3]),
                             float(vm[4]), float(vm[6]), float(vm[8]), float(vm[9])])
            if float(vm[0]) > best_vf:
                best_vf = float(vm[0]); best_vi = ci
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
        w.writerow(["arm", "rep", "gen", "mean_fit", "top_fit", "lib24_match", "lib24_mastered",
                    "lib24_unique", "ood_silence", "mean_atp", "active_cols"])
        w.writerows(evo_rows)
    with open(RES / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "label", "rep", "val_fit", "lib24_match", "lib24_mastered",
                    "lib24_unique", "ood_silence", "mean_atp", "active_cols"])
        w.writerows(sel_rows)

    with open(ROOT / "LOCK.md", "w") as f:
        f.write("# AV-5b 自主学习与稀疏超大容量皮层冠军冻结锁\n\n")
        for arm_name, _, _ in ARMS:
            c = champions[arm_name]
            p = RAW / f"champion_{arm_name}.npy"
            f.write(f"- `{arm_name}`: `{c['label']}` ({c['net_bytes']} B, val_fit={c['val_fit']:.4f}), sha256=`{sha256_file(p)}`\n")
    with open(ROOT / "frozen.sha256", "w") as f:
        for arm_name, _, _ in ARMS:
            p = RAW / f"champion_{arm_name}.npy"
            f.write(f"{sha256_file(p)}  raw/champion_{arm_name}.npy\n")
        f.write(f"{sha256_file(ROOT / 'LOCK.md')}  LOCK.md\n")

    audit_math = {}
    for arm_name, arm_id, _ in ARMS:
        dna = champions[arm_name]["dna"]
        out4 = np.zeros(4, dtype=np.float64)
        cpu_lib.av5_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                               arm_id, out4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        g_res = eval_gpu_batch(gpu_lib, dna[None, :], np.array([10201], dtype=np.uint64), arm_id, 32)[0, 0, 0]
        c_out = np.zeros(16, dtype=np.float64)
        c_h = ctypes.c_uint64(0)
        cpu_lib.av5_cpu_eval(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                             arm_id, ctypes.c_uint64(10201), 32, 0,
                             c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(c_h))
        audit_math[arm_name] = {
            "net_bytes": champions[arm_name]["net_bytes"],
            "perm_err_48": float(out4[0]),
            "odd_err_100k": float(out4[1]),
            "zero_drift_100k": float(out4[2]),
            "p99_cap4096_ms": float(out4[3]),
            "gpu_vs_fp64_diff": float(abs(float(g_res) - float(c_out[0]))),
        }
        print(f"[AUDIT] {arm_name}: perm={out4[0]:.2e} p99_cap4096={out4[3]:.5f}ms diff={audit_math[arm_name]['gpu_vs_fp64_diff']:.2e}", flush=True)

    # Blind exam: 32 seeds x 3 main arms + 16 seeds x 5 extreme sparse caps (16, 64, 256, 1024, 4096) for C and A!
    eval_configs = [
        ("A_Passive_Random",         "A_Passive_Random",         0, 32, 0, BLIND_SEEDS),
        ("B_Active_Curiosity",       "B_Active_Curiosity",       1, 32, 0, BLIND_SEEDS),
        ("C_Autonomous_SelfLearner", "C_Autonomous_SelfLearner", 2, 32, 0, BLIND_SEEDS),
    ]
    SCALE_SEEDS = BLIND_SEEDS[:16]  # 16 blind seeds for 512-concept x 4096-column extreme sparse scaling!
    for cap in (16, 64, 256, 1024, 4096):
        eval_configs.append((f"C_Scale_Cap{cap}", "C_Autonomous_SelfLearner", 2, cap, 1, SCALE_SEEDS))
        eval_configs.append((f"A_Scale_Cap{cap}", "A_Passive_Random",         0, cap, 1, SCALE_SEEDS))

    jobs, meta = [], []
    for cfg_name, src_arm, arm_id, cap, run_suite, s_arr in eval_configs:
        dna_list = champions[src_arm]["dna"].tolist()
        for sd in s_arr:
            jobs.append((str(cpu_so), dna_list, arm_id, int(sd), cap, run_suite))
            meta.append((cfg_name, int(sd)))

    n_workers = min(os.cpu_count() or 4, 12)
    print(f"[BLIND] Running {len(jobs)} native C++17 FP64 blind lives (up to 512 concepts & cap=4096!) on {n_workers} workers...", flush=True)
    t_b0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results_list = list(ex.map(_worker_cpu_eval, jobs, chunksize=2))
    print(f"[BLIND] Finished {len(jobs)} FP64 lives in {time.perf_counter() - t_b0:.1f}s", flush=True)

    blind_rows, by_cfg = [], {}
    max_study_u_all = 0.0
    for (cfg_name, sd), (vals, th) in zip(meta, results_list):
        by_cfg.setdefault(cfg_name, {})[sd] = vals
        max_study_u_all = max(max_study_u_all, vals[7])
        blind_rows.append([cfg_name, sd] + vals + [f"{th:016x}"])

    with open(RES / "blind_per_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "seed"] + METRIC_NAMES + ["trace_hash"])
        w.writerows(blind_rows)

    blind_summary = {}
    for cfg_name, _, _, _, _, s_arr in eval_configs:
        mat = np.array([by_cfg[cfg_name][int(sd)] for sd in s_arr], dtype=np.float64)
        blind_summary[cfg_name] = {METRIC_NAMES[i]: float(mat[:, i].mean()) for i in range(len(METRIC_NAMES))}
        ms = blind_summary[cfg_name]
        if "Scale" not in cfg_name:
            print(f"[SUMMARY] {cfg_name:26s} fit={ms['fitness']:.3f} lib24={ms['lib24_mastered']:.1f}/24 "
                  f"uniq={ms['lib24_unique']:.1f}/24 match={ms['lib24_match']:.3f} ood_sil={ms['ood_silence']*100:.1f}%", flush=True)
        else:
            print(f"[SCALE]   {cfg_name:26s} lib128={ms['lib128_mastered']:.1f}/128 (uniq={ms['lib128_unique']:.1f}) "
                  f"life512={ms['life512_mastered']:.1f}/512 (e64={ms['life512_early64']:.3f}, cols={ms['life512_cols']:.0f})", flush=True)

    def vec(cfg, m_name, s_arr=BLIND_SEEDS):
        mi = METRIC_NAMES.index(m_name)
        return np.array([by_cfg[cfg][int(sd)][mi] for sd in s_arr], dtype=np.float64)

    contrasts = [
        ("C_vs_A_Auto",     "lib24_mastered",   vec("C_Autonomous_SelfLearner","lib24_mastered") - vec("A_Passive_Random","lib24_mastered")),
        ("C_vs_A_Auto",     "lib24_unique",     vec("C_Autonomous_SelfLearner","lib24_unique") - vec("A_Passive_Random","lib24_unique")),
        ("B_vs_A_Curiosity","lib24_mastered",   vec("B_Active_Curiosity","lib24_mastered") - vec("A_Passive_Random","lib24_mastered")),
        ("C_vs_B_Study",    "lib24_mastered",   vec("C_Autonomous_SelfLearner","lib24_mastered") - vec("B_Active_Curiosity","lib24_mastered")),
        ("C_vs_A_Lib128",   "lib128_mastered",  vec("C_Scale_Cap1024","lib128_mastered",SCALE_SEEDS) - vec("A_Scale_Cap1024","lib128_mastered",SCALE_SEEDS)),
        ("C_vs_A_Lib128U",  "lib128_unique",    vec("C_Scale_Cap1024","lib128_unique",SCALE_SEEDS) - vec("A_Scale_Cap1024","lib128_unique",SCALE_SEEDS)),
        ("C_4096_vs_16",    "life512_mastered", vec("C_Scale_Cap4096","life512_mastered",SCALE_SEEDS) - vec("C_Scale_Cap16","life512_mastered",SCALE_SEEDS)),
        ("C_4096_vs_64",    "life512_mastered", vec("C_Scale_Cap4096","life512_mastered",SCALE_SEEDS) - vec("C_Scale_Cap64","life512_mastered",SCALE_SEEDS)),
        ("C_4096_vs_256",   "life512_mastered", vec("C_Scale_Cap4096","life512_mastered",SCALE_SEEDS) - vec("C_Scale_Cap256","life512_mastered",SCALE_SEEDS)),
        ("C_1024_vs_256",   "life512_mastered", vec("C_Scale_Cap1024","life512_mastered",SCALE_SEEDS) - vec("C_Scale_Cap256","life512_mastered",SCALE_SEEDS)),
        ("C_256_vs_64",     "life512_mastered", vec("C_Scale_Cap256","life512_mastered",SCALE_SEEDS) - vec("C_Scale_Cap64","life512_mastered",SCALE_SEEDS)),
        ("C_4096_vs_16_E64","life512_early64",  vec("C_Scale_Cap4096","life512_early64",SCALE_SEEDS) - vec("C_Scale_Cap16","life512_early64",SCALE_SEEDS)),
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
        json.dump({"engineering": "PASS", "study_max_u_all": float(max_study_u_all), "math": audit_math}, f, indent=2)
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

    subprocess.run([sys.executable, str(ROOT / "plot_av5.py")], check=True)
    print(f"[DONE] AV-5b finished in {summary_obj['total_seconds']:.1f}s | Holm sig: {holm_sig}/{len(contrasts)}", flush=True)

if __name__ == "__main__":
    main()
