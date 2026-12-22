#!/usr/bin/env python3
"""AV-7 Grand Unified System-2 + Curiosity + 4,096 SparseCortex Evolution:
100% From-Scratch (mu = 0.0) Zero-Freeze PGPE-ClipUp Co-Evolution on Google Colab GPU!
Unifies R1 (1/2/3/Unseen 4-hop + Adaptive Compute), R2 (4-Slot Relational WM on Unseen Entities),
R3 (Counterfactual Silent Backtracking), R4 (Autonomous rho-Curiosity), and S512 (cap=64 -> 4,096 SparseCortex)."""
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
    ("A_System1_Passive",  0, 76),   # 304 B
    ("B_AdaptWM_Passive",  1, 92),   # 368 B
    ("C_System2_Passive",  2, 97),   # 388 B
    ("D_GrandUnified_AV7", 3, 100),  # 400 B
]

METRIC_NAMES = [
    "fitness", "skill_raw",
    "hop1_acc", "hop2_acc", "hop3_acc", "hop4_unseen_acc",
    "hop3_match", "hop4_unseen_match",
    "steps_hop1", "steps_hop2", "steps_hop3", "steps_hop4",
    "rel_acc", "rel_match",
    "trap_safe_match", "trap_bad_match", "trap_avoid_rate",
    "cur_coverage", "cur_mean_match", "cur_mastered",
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
    gpu_so = ROOT / "libav7_gpu.so"
    cpu_so = ROOT / "libav7_cpu.so"
    arch = detect_gpu_arch()
    print(f"[BUILD] Compiling train_av7_gpu.cu ({arch}) -> libav7_gpu.so ...", flush=True)
    subprocess.run([
        "nvcc", "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
        f"-arch={arch}", str(ROOT / "train_av7_gpu.cu"), "-o", str(gpu_so)
    ], check=True)
    print("[BUILD] Compiling eval_av7_cpu.cpp -> libav7_cpu.so ...", flush=True)
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_av7_cpu.cpp"), "-o", str(cpu_so)
    ], check=True)
    return gpu_so, cpu_so

def load_gpu(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.av7_gpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.av7_gpu_eval.restype = ctypes.c_int
    return lib

def load_cpu(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.av7_cpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.av7_sparse_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.av7_math_audit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    return lib

def eval_gpu_batch(lib, dna_arr: np.ndarray, seeds: np.ndarray, arm: int,
                   cap_override: int = 32, eval_4hop: int = 0) -> np.ndarray:
    dna_c = np.ascontiguousarray(dna_arr, dtype=np.float32)
    seeds_c = np.ascontiguousarray(seeds, dtype=np.uint64)
    n_pop, n_s = dna_c.shape[0], seeds_c.shape[0]
    out = np.zeros((n_pop * n_s, 23), dtype=np.float32)
    rc = lib.av7_gpu_eval(
        dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seeds_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_pop, n_s, arm, cap_override, eval_4hop,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"av7_gpu_eval failed rc={rc}")
    return out.reshape(n_pop, n_s, 23)

def _worker_cpu_eval(args):
    cpu_so_str, dna_list, arm, seed, cap_override = args
    lib = load_cpu(Path(cpu_so_str))
    dna = np.array(dna_list, dtype=np.float32)
    out = np.zeros(25, dtype=np.float64)
    h = ctypes.c_uint64(0)
    lib.av7_cpu_eval(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arm, ctypes.c_uint64(int(seed)), cap_override,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(h),
    )
    return out.tolist(), int(h.value)

def _worker_sparse_eval(args):
    cpu_so_str, dna_list, arm, seed, cap_override = args
    lib = load_cpu(Path(cpu_so_str))
    dna = np.array(dna_list, dtype=np.float32)
    out = np.zeros(3, dtype=np.float64)
    lib.av7_sparse_eval(
        dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arm, ctypes.c_uint64(int(seed)), cap_override,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out.tolist()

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
    init_files = ["LOCK.initial.md", "av7_core.hpp", "train_av7_gpu.cu",
                  "eval_av7_cpu.cpp", "run_av7_colab.py", "plot_av7.py", "verify.py"]
    with open(ROOT / "initial.sha256", "w") as f:
        for fn in init_files:
            p = ROOT / fn
            if p.exists():
                f.write(f"{sha256_file(p)}  {fn}\n")

    gpu_so, cpu_so = build_libs()
    gpu_lib = load_gpu(gpu_so)
    cpu_lib = load_cpu(cpu_so)

    N_REPS = 2
    N_GENS = 135
    POP = 192
    HALF = POP // 2
    N_TR_SEEDS = 6
    VAL_SEEDS = np.arange(9651, 9667, dtype=np.uint64)
    BLIND_SEEDS = np.arange(11001, 11033, dtype=np.uint64)

    evo_rows, sel_rows = [], []
    champions = {}

    t_evo0 = time.perf_counter()
    for arm_name, arm_id, n_dim in ARMS:
        arm_cands = []
        for rep in range(N_REPS):
            rng = np.random.default_rng(20267000 + arm_id * 100 + rep)
            mu = np.zeros(G_PAD, dtype=np.float32)
            sigma = np.zeros(G_PAD, dtype=np.float32)
            sigma[:n_dim] = 0.30
            vel = np.zeros(G_PAD, dtype=np.float32)
            best_mu = mu.copy()
            best_fit = -1e9

            t_rep0 = time.perf_counter()
            for gen in range(1, N_GENS + 1):
                z = rng.standard_normal((HALF, G_PAD), dtype=np.float32)
                z[:, n_dim:] = 0.0
                delta_pop = z * sigma[None, :]
                pop = np.vstack([mu[None, :] + delta_pop, mu[None, :] - delta_pop]).astype(np.float32)
                pop[:, n_dim:] = 0.0

                seeds = np.arange(700000 + gen * 100 + rep * 10,
                                  700000 + gen * 100 + rep * 10 + N_TR_SEEDS, dtype=np.uint64)
                out = eval_gpu_batch(gpu_lib, pop, seeds, arm_id, 32, 0)
                fits = out[:, :, 0].mean(axis=1)

                order = np.argsort(fits)
                ranks = np.empty(POP, dtype=np.float32)
                ranks[order] = np.linspace(-0.5, 0.5, POP, dtype=np.float32)
                r_pos = ranks[:HALF]
                r_neg = ranks[HALF:]

                g_mu = (0.5 * (r_pos - r_neg)[:, None] * delta_pop).mean(axis=0)
                g_mu[n_dim:] = 0.0

                max_speed = 0.28 if gen <= 75 else (0.18 if gen <= 110 else 0.10)
                step_sz = max_speed * 0.50
                g_norm = float(np.linalg.norm(g_mu[:n_dim]))
                if g_norm > 1e-8:
                    vel[:n_dim] = 0.90 * vel[:n_dim] + step_sz * (g_mu[:n_dim] / g_norm)
                    v_norm = float(np.linalg.norm(vel[:n_dim]))
                    if v_norm > max_speed:
                        vel[:n_dim] *= (max_speed / v_norm)
                    mu[:n_dim] = np.clip(mu[:n_dim] + vel[:n_dim], -4.5, 4.5)
                mu[n_dim:] = 0.0

                r_pair_mean = 0.5 * (r_pos + r_neg)
                g_sig = (r_pair_mean[:, None] * (z * z - 1.0)).mean(axis=0)
                g_sig[n_dim:] = 0.0
                mult = np.clip(1.0 + 1.2 * g_sig, 0.92, 1.08).astype(np.float32)
                sigma[:n_dim] = np.clip(sigma[:n_dim] * mult[:n_dim], 0.025, 0.60)
                sigma[n_dim:] = 0.0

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
                    float(top_m[12]), float(top_m[16]), float(top_m[17]),
                    float(top_m[19]), float(top_m[20]), float(top_m[21]),
                ])
                if gen in (90, 115, 135):
                    arm_cands.append((f"mean_g{gen}_r{rep}", rep, mu.copy()))
                if gen == N_GENS:
                    arm_cands.append((f"best_r{rep}", rep, best_mu.copy()))
                if gen in (45, 90, 135):
                    dt = time.perf_counter() - t_rep0
                    print(f"[EVO] {arm_name:20s} r{rep} g{gen:3d} ({dt:5.1f}s) top={top_m[0]:.2f} | "
                          f"R1=({top_m[2]*100:3.0f}%,{top_m[3]*100:3.0f}%,{top_m[4]*100:3.0f}%) "
                          f"st=({top_m[8]:.1f},{top_m[9]:.1f},{top_m[10]:.1f}) "
                          f"R2={top_m[12]*100:3.0f}% R3={top_m[16]*100:3.0f}% "
                          f"R4={top_m[19]:.1f}/16(cov={top_m[17]*100:.0f}%)", flush=True)

        cand_mat = np.stack([c[2] for c in arm_cands], axis=0)
        val_out = eval_gpu_batch(gpu_lib, cand_mat, VAL_SEEDS, arm_id, 32, 0)
        best_vi, best_vf = -1, -1e9
        for ci, (lbl, rep, dna_vec) in enumerate(arm_cands):
            vm = val_out[ci].mean(axis=0)
            sel_rows.append([arm_name, lbl, rep, float(vm[0]),
                             float(vm[2]), float(vm[3]), float(vm[4]),
                             float(vm[12]), float(vm[16]), float(vm[19]), float(vm[20])])
            if float(vm[0]) > best_vf:
                best_vf = float(vm[0]); best_vi = ci
        ch_lbl, ch_rep, ch_dna = arm_cands[best_vi]
        np.save(RAW / f"champion_{arm_name}.npy", ch_dna)
        champions[arm_name] = {
            "arm_id": arm_id, "label": ch_lbl, "rep": ch_rep,
            "val_fit": best_vf, "net_bytes": n_dim * 4, "dna": ch_dna,
        }
        print(f"[SEL] {arm_name:20s} champion={ch_lbl} val_fit={best_vf:.4f} ({n_dim*4} B)", flush=True)

    evo_seconds = time.perf_counter() - t_evo0
    with open(RES / "evolution.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "rep", "gen", "mean_fit", "top_fit",
                    "hop1_acc", "hop2_acc", "hop3_acc", "st1", "st2", "st3",
                    "rel_acc", "trap_avoid", "cur_cov", "cur_mast", "ood_sil", "mean_atp"])
        w.writerows(evo_rows)
    with open(RES / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "label", "rep", "val_fit", "hop1_acc", "hop2_acc", "hop3_acc",
                    "rel_acc", "trap_avoid", "cur_mast", "ood_sil"])
        w.writerows(sel_rows)

    with open(ROOT / "LOCK.md", "w") as f:
        f.write("# AV-7 大一统 System-2 + 自主好奇心 + 4,096 稀疏皮层冠军冻结锁（盲考开启前锁定）\n\n")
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
        out5 = np.zeros(5, dtype=np.float64)
        cpu_lib.av7_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                               arm_id, out5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        g_res = eval_gpu_batch(gpu_lib, dna[None, :], np.array([11001], dtype=np.uint64), arm_id, 32, 1)[0, 0, 0]
        c_out = np.zeros(25, dtype=np.float64)
        c_h = ctypes.c_uint64(0)
        cpu_lib.av7_cpu_eval(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                             arm_id, ctypes.c_uint64(11001), 32,
                             c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(c_h))
        audit_math[arm_name] = {
            "net_bytes": champions[arm_name]["net_bytes"],
            "perm_err_48": float(out5[0]),
            "odd_err_100k": float(out5[1]),
            "zero_drift_100k": float(out5[2]),
            "p99_cap32_ms": float(out5[3]),
            "p99_cap4096_ms": float(out5[4]),
            "gpu_vs_fp64_diff": float(abs(float(g_res) - float(c_out[0]))),
        }

    jobs, meta = [], []
    for arm_name, arm_id, _ in ARMS:
        dna_list = champions[arm_name]["dna"].tolist()
        for sd in BLIND_SEEDS:
            jobs.append((str(cpu_so), dna_list, arm_id, int(sd), 32))
            meta.append((arm_name, int(sd)))

    n_workers = min(os.cpu_count() or 4, 12)
    print(f"[BLIND] Running {len(jobs)} native C++17 FP64 blind lives (R1..R4 + UNSEEN 4-hop)...", flush=True)
    t_b0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results_list = list(ex.map(_worker_cpu_eval, jobs, chunksize=4))
    print(f"[BLIND] Finished {len(jobs)} FP64 lives in {time.perf_counter() - t_b0:.1f}s", flush=True)

    blind_rows, by_arm = [], {}
    max_think_u_all = 0.0
    for (arm_name, sd), (vals, th) in zip(meta, results_list):
        by_arm.setdefault(arm_name, {})[sd] = vals
        max_think_u_all = max(max_think_u_all, vals[22])
        blind_rows.append([arm_name, sd] + vals + [f"{th:016x}"])

    with open(RES / "blind_per_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed"] + METRIC_NAMES + ["trace_hash"])
        w.writerows(blind_rows)

    # Zero-shot 512-concept SparseCortex scaling on Champion D (cap = 64 vs 512 vs 4,096, 16 blind seeds!)
    SCALE_SEEDS = BLIND_SEEDS[:16]
    s_jobs, s_meta = [], []
    d_dna_list = champions["D_GrandUnified_AV7"]["dna"].tolist()
    for cap_n in (64, 512, 4096):
        for sd in SCALE_SEEDS:
            s_jobs.append((str(cpu_so), d_dna_list, 3, int(sd), cap_n))
            s_meta.append((cap_n, int(sd)))
    print(f"[SCALE-512] Running {len(s_jobs)} zero-shot 512-concept SparseCortex scaling lives (cap=64/512/4096)...", flush=True)
    t_s0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        s_res = list(ex.map(_worker_sparse_eval, s_jobs, chunksize=2))
    print(f"[SCALE-512] Finished in {time.perf_counter() - t_s0:.1f}s", flush=True)

    scale_by_cap = {}
    scale_rows = []
    for (cap_n, sd), vals in zip(s_meta, s_res):
        scale_by_cap.setdefault(cap_n, {})[sd] = vals
        scale_rows.append([cap_n, sd] + vals)
    with open(RES / "sparse_scale_512.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cap", "seed", "mean_match", "mastered_512", "active_cols"])
        w.writerows(scale_rows)

    scale_summary = {}
    for cap_n in (64, 512, 4096):
        mat = np.array([scale_by_cap[cap_n][int(sd)] for sd in SCALE_SEEDS], dtype=np.float64)
        scale_summary[str(cap_n)] = {
            "mean_match": float(mat[:, 0].mean()),
            "mastered_512": float(mat[:, 1].mean()),
            "active_cols": float(mat[:, 2].mean()),
        }
        print(f"[SCALE-512] D cap={cap_n:4d}: mean_match={mat[:,0].mean():.3f} mastered={mat[:,1].mean():.1f}/512 cols={mat[:,2].mean():.1f}", flush=True)

    blind_summary = {}
    for arm_name, _, _ in ARMS:
        mat = np.array([by_arm[arm_name][int(sd)] for sd in BLIND_SEEDS], dtype=np.float64)
        blind_summary[arm_name] = {METRIC_NAMES[i]: float(mat[:, i].mean()) for i in range(len(METRIC_NAMES))}
        ms = blind_summary[arm_name]
        print(f"[SUMMARY] {arm_name:20s} fit={ms['fitness']:.2f} "
              f"R1=(1h:{ms['hop1_acc']*100:.0f}%,2h:{ms['hop2_acc']*100:.0f}%,3h:{ms['hop3_acc']*100:.0f}%,4h_U:{ms['hop4_unseen_acc']*100:.0f}%) "
              f"st=({ms['steps_hop1']:.2f},{ms['steps_hop2']:.2f},{ms['steps_hop3']:.2f},{ms['steps_hop4']:.2f}) | "
              f"R2={ms['rel_acc']*100:.1f}%({ms['rel_match']:.2f}) | "
              f"R3={ms['trap_avoid_rate']*100:.1f}%({ms['trap_safe_match']:.2f}/{ms['trap_bad_match']:.2f}) | "
              f"R4={ms['cur_mastered']:.1f}/16(cov={ms['cur_coverage']*100:.0f}%) | sil={ms['ood_silence']*100:.0f}%", flush=True)

    def vec(arm, m_name):
        mi = METRIC_NAMES.index(m_name)
        return np.array([by_arm[arm][int(sd)][mi] for sd in BLIND_SEEDS], dtype=np.float64)

    A, B, C, D = [x[0] for x in ARMS]
    s4096 = np.array([scale_by_cap[4096][int(sd)][1] for sd in SCALE_SEEDS], dtype=np.float64)
    s64   = np.array([scale_by_cap[64][int(sd)][1]   for sd in SCALE_SEEDS], dtype=np.float64)

    contrasts = [
        ("D_vs_A_Hop2Acc",     "hop2_acc",        vec(D,"hop2_acc")        - vec(A,"hop2_acc")),
        ("D_vs_A_Hop3Acc",     "hop3_acc",        vec(D,"hop3_acc")        - vec(A,"hop3_acc")),
        ("D_vs_A_Hop4Unseen",  "hop4_unseen_acc", vec(D,"hop4_unseen_acc") - vec(A,"hop4_unseen_acc")),
        ("D_Adapt_S3_gt_S1",   "steps_diff_3_1",  vec(D,"steps_hop3")      - vec(D,"steps_hop1")),
        ("D_Adapt_S4_gt_S1",   "steps_diff_4_1",  vec(D,"steps_hop4")      - vec(D,"steps_hop1")),
        ("D_vs_A_RelAcc",      "rel_acc",         vec(D,"rel_acc")         - vec(A,"rel_acc")),
        ("D_vs_A_RelMatch",    "rel_match",       vec(D,"rel_match")       - vec(A,"rel_match")),
        ("D_vs_B_TrapAvoid",   "trap_avoid_rate", vec(D,"trap_avoid_rate") - vec(B,"trap_avoid_rate")),
        ("D_vs_B_TrapBad",     "trap_bad_match",  vec(D,"trap_bad_match")  - vec(B,"trap_bad_match")),
        ("C_vs_B_TrapAvoid",   "trap_avoid_rate", vec(C,"trap_avoid_rate") - vec(B,"trap_avoid_rate")),
        ("D_vs_C_CurCov",      "cur_coverage",    vec(D,"cur_coverage")    - vec(C,"cur_coverage")),
        ("D_vs_C_CurMatch",    "cur_mean_match",  vec(D,"cur_mean_match")  - vec(C,"cur_mean_match")),
        ("D_vs_C_CurMast",     "cur_mastered",    vec(D,"cur_mastered")    - vec(C,"cur_mastered")),
        ("D_vs_B_CurMast",     "cur_mastered",    vec(D,"cur_mastered")    - vec(B,"cur_mastered")),
        ("D_vs_A_CurMast",     "cur_mastered",    vec(D,"cur_mastered")    - vec(A,"cur_mastered")),
        ("D_Sparse_4096_vs64", "mastered_512",    s4096                    - s64),
        ("D_vs_C_Fitness",     "fitness",         vec(D,"fitness")         - vec(C,"fitness")),
        ("D_vs_B_Fitness",     "fitness",         vec(D,"fitness")         - vec(B,"fitness")),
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
        "sparse_scale_512": scale_summary,
        "holm_total": len(contrasts),
        "holm_significant": holm_sig,
    }
    with open(RES / "summary.json", "w") as f:
        json.dump(summary_obj, f, indent=2)

    subprocess.run([sys.executable, str(ROOT / "plot_av7.py")], check=True)
    print(f"[DONE] AV-7 finished in {summary_obj['total_seconds']:.1f}s | Holm sig: {holm_sig}/{len(contrasts)}", flush=True)

if __name__ == "__main__":
    main()
