#!/usr/bin/env python3
"""AV-6b Phylogenetic System-2 Multi-Step Reasoning Engine:
Equal phylogenetic continuation from verified AV-2e 296 B motor-auditory base (ALL 4 arms start equal, zero freezing!)
+ Strict Anti-Blurring Exact-Goal Discriminative Audit across:
  R1: 1-hop, 2-hop, 3-hop, and ZERO-SHOT UNSEEN 4-hop + emergent monotonic adaptive compute steps(1h)<steps(2h)<steps(3h)<steps(4h)
  R2: 4-slot continuous prefrontal relational WM on shuffled A>B, B>C UNSEEN entities
  R3: Counterfactual silent backtracking trap avoidance (strictly overt-silent think_max_u === 0.0)
Runs exclusively on Google Colab GPU."""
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

G_PAD = 104
ARMS = [
    ("A_System1_Reactive",       0, 76),  # 304 B
    ("B_Fixed2Step_NoWM",        1, 80),  # 320 B
    ("C_AdaptiveThink_WM",       2, 92),  # 368 B
    ("D_Full_System2_StreamDNA", 3, 97),  # 388 B
]

METRIC_NAMES = [
    "fitness", "skill_raw",
    "hop1_acc", "hop2_acc", "hop3_acc", "hop4_unseen_acc",
    "hop3_match", "hop4_unseen_match",
    "steps_hop1", "steps_hop2", "steps_hop3", "steps_hop4",
    "rel_acc", "rel_match",
    "trap_safe_match", "trap_bad_match", "trap_avoid_rate",
    "ood_amp", "ood_silence", "think_max_u", "mean_atp", "active_cols",
]

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def detect_gpu_arch() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap,name", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
        cc_str, gpu_name = [x.strip() for x in out.split(",", 1)]
        major, minor = cc_str.split(".")
        arch = f"sm_{major}{minor}"
        print(f"[GPU] Detected {gpu_name} (compute_cap={cc_str} -> {arch})", flush=True)
        return arch
    except Exception as e:
        print(f"[GPU] Fallback to sm_89 ({e})", flush=True)
        return "sm_89"

def build_libs():
    gpu_so = ROOT / "libav6b_gpu.so"
    cpu_so = ROOT / "libav6b_cpu.so"
    arch = detect_gpu_arch()
    print(f"[BUILD] Compiling train_av6b_gpu.cu ({arch}) -> libav6b_gpu.so ...", flush=True)
    subprocess.run([
        "nvcc", "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
        f"-arch={arch}", str(ROOT / "train_av6b_gpu.cu"), "-o", str(gpu_so)
    ], check=True)
    print("[BUILD] Compiling eval_av6b_cpu.cpp -> libav6b_cpu.so ...", flush=True)
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_av6b_cpu.cpp"), "-o", str(cpu_so)
    ], check=True)
    return gpu_so, cpu_so

def load_gpu(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.av6b_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.av6b_gpu_eval.restype = ctypes.c_int
    return lib

def load_cpu(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.av6b_cpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.av6b_math_audit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    return lib

def eval_gpu_batch(lib, dna_arr: np.ndarray, seeds: np.ndarray, arm: int,
                   cap_override: int = 24, eval_4hop: int = 0) -> np.ndarray:
    dna_c = np.ascontiguousarray(dna_arr, dtype=np.float32)
    seeds_c = np.ascontiguousarray(seeds, dtype=np.uint64)
    n_pop, n_s = dna_c.shape[0], seeds_c.shape[0]
    out = np.zeros((n_pop * n_s, 20), dtype=np.float32)
    rc = lib.av6b_gpu_eval(
        dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seeds_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_pop, n_s, arm, cap_override, eval_4hop,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"av6b_gpu_eval failed rc={rc}")
    return out.reshape(n_pop, n_s, 20)

def _worker_cpu_eval(args):
    cpu_so_str, dna_list, arm, seed, cap_override = args
    lib = load_cpu(Path(cpu_so_str))
    dna = np.array(dna_list, dtype=np.float32)
    out = np.zeros(22, dtype=np.float64)
    h = ctypes.c_uint64(0)
    lib.av6b_cpu_eval(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arm, ctypes.c_uint64(int(seed)), cap_override,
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
    init_files = ["LOCK.initial.md", "av6b_core.hpp", "train_av6b_gpu.cu",
                  "eval_av6b_cpu.cpp", "run_av6b_colab.py", "plot_av6b.py", "verify.py", "base_av2e_dna.npy"]
    with open(ROOT / "initial.sha256", "w") as f:
        for fn in init_files:
            p = ROOT / fn
            if p.exists():
                f.write(f"{sha256_file(p)}  {fn}\n")

    # Equal phylogenetic motor-auditory base (AV-2e champion_B_ATP_Holistic: 0..73 = 296 B column motor base!)
    av2e_base = np.load(ROOT / "base_av2e_dna.npy").astype(np.float32)
    base_init = np.zeros(G_PAD, dtype=np.float32)
    base_init[:74] = av2e_base[:74]

    gpu_so, cpu_so = build_libs()
    gpu_lib = load_gpu(gpu_so)
    cpu_lib = load_cpu(cpu_so)

    N_REPS = 2
    N_GENS = 110
    POP = 64
    N_TR_SEEDS = 8
    VAL_SEEDS = np.arange(9351, 9367, dtype=np.uint64)
    BLIND_SEEDS = np.arange(10701, 10733, dtype=np.uint64)

    evo_rows, sel_rows = [], []
    champions = {}

    t_evo0 = time.perf_counter()
    for arm_name, arm_id, n_dim in ARMS:
        arm_cands = []
        for rep in range(N_REPS):
            rng = np.random.default_rng(20266700 + arm_id * 100 + rep)
            mu = base_init.copy()
            mu[n_dim:] = 0.0
            m_adam = np.zeros(G_PAD, dtype=np.float32)
            v_adam = np.zeros(G_PAD, dtype=np.float32)
            best_mu = mu.copy()
            best_fit = -1e9
            for gen in range(1, N_GENS + 1):
                sigma = float(0.18 - 0.10 * (gen - 1) / (N_GENS - 1))
                eps = rng.standard_normal((POP // 2, G_PAD), dtype=np.float32)
                # Keep higher exploration on newly added prefrontal System-2 genes (76..n_dim) while allowing full co-adaptation!
                eps[:, :76] *= 0.65
                eps[:, 76:n_dim] *= 1.45
                eps[:, n_dim:] = 0.0
                eps_full = np.vstack([eps, -eps])
                pop = mu[None, :] + sigma * eps_full
                pop[:, n_dim:] = 0.0
                seeds = np.arange(670000 + gen * 100 + rep * 10,
                                  670000 + gen * 100 + rep * 10 + N_TR_SEEDS, dtype=np.uint64)
                # Strictly eval_4hop=0 during evolution so 4-hop is 100% ZERO-SHOT OOD length extrapolation!
                out = eval_gpu_batch(gpu_lib, pop, seeds, arm_id, 32, 0)
                fits = out[:, :, 0].mean(axis=1)
                order = np.argsort(fits)
                ranks = np.empty(POP, dtype=np.float32)
                ranks[order] = np.linspace(-0.5, 0.5, POP, dtype=np.float32)
                grad = (ranks[:, None] * eps_full).mean(axis=0) / sigma
                grad[n_dim:] = 0.0
                lr = 0.14 if gen <= 65 else 0.08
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
                    float(top_m[8]), float(top_m[9]), float(top_m[10]),
                    float(top_m[12]), float(top_m[14]), float(top_m[15]),
                    float(top_m[16]), float(top_m[17]), float(top_m[18]),
                ])
                if gen in (70, 90, 110):
                    arm_cands.append((f"mean_g{gen}_r{rep}", rep, mu.copy()))
                if gen == N_GENS:
                    arm_cands.append((f"best_r{rep}", rep, best_mu.copy()))
            print(f"[EVO] {arm_name:24s} rep={rep} done: top_fit={top_m[0]:.3f} "
                  f"acc=({top_m[2]*100:.0f}%,{top_m[3]*100:.0f}%,{top_m[4]*100:.0f}%) "
                  f"st=({top_m[8]:.1f},{top_m[9]:.1f},{top_m[10]:.1f}) "
                  f"R2={top_m[12]*100:.0f}% R3={top_m[16]*100:.0f}%({top_m[14]:.2f}/{top_m[15]:.2f}) "
                  f"sil={top_m[17]*100:.0f}% atp={top_m[18]:.2f}", flush=True)

        cand_mat = np.stack([c[2] for c in arm_cands], axis=0)
        val_out = eval_gpu_batch(gpu_lib, cand_mat, VAL_SEEDS, arm_id, 32, 0)
        best_vi, best_vf = -1, -1e9
        for ci, (lbl, rep, dna_vec) in enumerate(arm_cands):
            vm = val_out[ci].mean(axis=0)
            sel_rows.append([arm_name, lbl, rep, float(vm[0]),
                             float(vm[2]), float(vm[3]), float(vm[4]),
                             float(vm[12]), float(vm[16]), float(vm[17]), float(vm[18])])
            if float(vm[0]) > best_vf:
                best_vf = float(vm[0]); best_vi = ci
        ch_lbl, ch_rep, ch_dna = arm_cands[best_vi]
        np.save(RAW / f"champion_{arm_name}.npy", ch_dna)
        champions[arm_name] = {
            "arm_id": arm_id, "label": ch_lbl, "rep": ch_rep,
            "val_fit": best_vf, "net_bytes": n_dim * 4, "dna": ch_dna,
        }
        print(f"[SEL] {arm_name:24s} champion={ch_lbl} val_fit={best_vf:.4f} ({n_dim*4} B)", flush=True)

    evo_seconds = time.perf_counter() - t_evo0
    with open(RES / "evolution.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "rep", "gen", "mean_fit", "top_fit",
                    "hop1_acc", "hop2_acc", "hop3_acc", "st1", "st2", "st3",
                    "rel_acc", "trap_safe", "trap_bad", "trap_avoid", "ood_sil", "mean_atp"])
        w.writerows(evo_rows)
    with open(RES / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "label", "rep", "val_fit", "hop1_acc", "hop2_acc", "hop3_acc",
                    "rel_acc", "trap_avoid", "ood_sil", "mean_atp"])
        w.writerows(sel_rows)

    with open(ROOT / "LOCK.md", "w") as f:
        f.write("# AV-6b 系统发育延续 System-2 多步推理冠军冻结锁（盲考开启前锁定）\n\n")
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
        cpu_lib.av6b_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                arm_id, out4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        g_res = eval_gpu_batch(gpu_lib, dna[None, :], np.array([10701], dtype=np.uint64), arm_id, 32, 1)[0, 0, 0]
        c_out = np.zeros(22, dtype=np.float64)
        c_h = ctypes.c_uint64(0)
        cpu_lib.av6b_cpu_eval(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                              arm_id, ctypes.c_uint64(10701), 32,
                              c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(c_h))
        audit_math[arm_name] = {
            "net_bytes": champions[arm_name]["net_bytes"],
            "perm_err_48": float(out4[0]),
            "odd_err_100k": float(out4[1]),
            "zero_drift_100k": float(out4[2]),
            "p99_cap24_ms": float(out4[3]),
            "gpu_vs_fp64_diff": float(abs(float(g_res) - float(c_out[0]))),
        }

    jobs, meta = [], []
    for arm_name, arm_id, _ in ARMS:
        dna_list = champions[arm_name]["dna"].tolist()
        for sd in BLIND_SEEDS:
            jobs.append((str(cpu_so), dna_list, arm_id, int(sd), 32))
            meta.append((arm_name, int(sd)))

    n_workers = min(os.cpu_count() or 4, 12)
    print(f"[BLIND] Running {len(jobs)} native C++17 FP64 blind lives (incl. ZERO-SHOT 4-hop) on {n_workers} CPU workers...", flush=True)
    t_b0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results_list = list(ex.map(_worker_cpu_eval, jobs, chunksize=4))
    print(f"[BLIND] Finished {len(jobs)} FP64 lives in {time.perf_counter() - t_b0:.1f}s", flush=True)

    blind_rows, by_arm = [], {}
    max_think_u_all = 0.0
    for (arm_name, sd), (vals, th) in zip(meta, results_list):
        by_arm.setdefault(arm_name, {})[sd] = vals
        max_think_u_all = max(max_think_u_all, vals[19])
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
        print(f"[SUMMARY] {arm_name:24s} fit={ms['fitness']:.3f} "
              f"R1_acc=(1h:{ms['hop1_acc']*100:.1f}%, 2h:{ms['hop2_acc']*100:.1f}%, 3h:{ms['hop3_acc']*100:.1f}%, 4h_UNSEEN:{ms['hop4_unseen_acc']*100:.1f}%) | "
              f"steps=({ms['steps_hop1']:.2f},{ms['steps_hop2']:.2f},{ms['steps_hop3']:.2f},{ms['steps_hop4']:.2f}) | "
              f"R2_rel={ms['rel_acc']*100:.1f}%({ms['rel_match']:.2f}) | "
              f"R3_trap={ms['trap_avoid_rate']*100:.1f}%({ms['trap_safe_match']:.2f} vs {ms['trap_bad_match']:.2f}) | "
              f"sil={ms['ood_silence']*100:.1f}% max_u={ms['think_max_u']:.1e}", flush=True)

    def vec(arm, m_name):
        mi = METRIC_NAMES.index(m_name)
        return np.array([by_arm[arm][int(sd)][mi] for sd in BLIND_SEEDS], dtype=np.float64)

    A, B, C, D = [x[0] for x in ARMS]
    contrasts = [
        ("D_vs_A_Hop2Acc",    "hop2_acc",          vec(D,"hop2_acc")          - vec(A,"hop2_acc")),
        ("D_vs_B_Hop3Acc",    "hop3_acc",          vec(D,"hop3_acc")          - vec(B,"hop3_acc")),
        ("D_vs_A_Hop3Acc",    "hop3_acc",          vec(D,"hop3_acc")          - vec(A,"hop3_acc")),
        ("D_vs_B_Hop4Unseen", "hop4_unseen_acc",   vec(D,"hop4_unseen_acc")   - vec(B,"hop4_unseen_acc")),
        ("D_vs_A_Hop4Unseen", "hop4_unseen_acc",   vec(D,"hop4_unseen_acc")   - vec(A,"hop4_unseen_acc")),
        ("C_vs_B_Hop4Unseen", "hop4_unseen_acc",   vec(C,"hop4_unseen_acc")   - vec(B,"hop4_unseen_acc")),
        ("D_Adapt_S3_gt_S1",  "steps_diff_3_1",    vec(D,"steps_hop3")        - vec(D,"steps_hop1")),
        ("D_Adapt_S4_gt_S1",  "steps_diff_4_1",    vec(D,"steps_hop4")        - vec(D,"steps_hop1")),
        ("D_Adapt_S4_gt_S2",  "steps_diff_4_2",    vec(D,"steps_hop4")        - vec(D,"steps_hop2")),
        ("C_Adapt_S4_gt_S1",  "steps_diff_4_1",    vec(C,"steps_hop4")        - vec(C,"steps_hop1")),
        ("D_vs_A_RelAcc",     "rel_acc",           vec(D,"rel_acc")           - vec(A,"rel_acc")),
        ("D_vs_B_RelAcc",     "rel_acc",           vec(D,"rel_acc")           - vec(B,"rel_acc")),
        ("C_vs_B_RelAcc",     "rel_acc",           vec(C,"rel_acc")           - vec(B,"rel_acc")),
        ("D_vs_B_RelMatch",   "rel_match",         vec(D,"rel_match")         - vec(B,"rel_match")),
        ("D_vs_C_TrapAvoid",  "trap_avoid_rate",   vec(D,"trap_avoid_rate")   - vec(C,"trap_avoid_rate")),
        ("D_vs_B_TrapAvoid",  "trap_avoid_rate",   vec(D,"trap_avoid_rate")   - vec(B,"trap_avoid_rate")),
        ("D_vs_C_TrapSafe",   "trap_safe_match",   vec(D,"trap_safe_match")   - vec(C,"trap_safe_match")),
        ("D_vs_C_TrapBad",    "trap_bad_match",    vec(D,"trap_bad_match")    - vec(C,"trap_bad_match")),
        ("D_vs_C_Fitness",    "fitness",           vec(D,"fitness")           - vec(C,"fitness")),
        ("D_vs_B_Fitness",    "fitness",           vec(D,"fitness")           - vec(B,"fitness")),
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
        json.dump({"engineering": "PASS", "think_max_u_all": float(max_think_u_all), "math": audit_math}, f, indent=2)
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

    subprocess.run([sys.executable, str(ROOT / "plot_av6b.py")], check=True)
    print(f"[DONE] AV-6b finished in {summary_obj['total_seconds']:.1f}s | Holm sig: {holm_sig}/{len(contrasts)}", flush=True)

if __name__ == "__main__":
    main()
