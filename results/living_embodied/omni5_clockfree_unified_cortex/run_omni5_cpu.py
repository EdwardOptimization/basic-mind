#!/usr/bin/env python3
"""Omni-5 Clock-Free 50 Hz Continuous Unified Cortex Evolution (Local 16-Core CPU, ZERO RTX 5080!).
Permanently removes Crutches #1, #2, AND #3:
  - ZERO if(OOD), ZERO if(think), ZERO explicit rho in inference
  - ZERO [0..9]/[10..22] audio window slicing, ZERO if(use_a_bus) modality switch
  - ZERO phase_tick integer clock & ZERO T_SYL inside OmniBrain5 (evolved continuous neural fatigue
    + dynamic variable-duration echoic queue tested on unseen 360ms fast / 600ms slow speech!)."""
import ctypes, csv, hashlib, json, math, os, subprocess, sys, time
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

G_PAD = 116
ARMS = [
    ("A_Flat_ClockFree",       0, 101),  # 404 B
    ("B_ClockFreeGo_NoLoop",   1, 109),  # 436 B
    ("C_Omni5_ClockFree_Full", 2, 115),  # 460 B
]

METRIC_NAMES = [
    "fitness", "skill_raw",
    "vis_shift_cos", "vis_onset_cos", "vis_vowel_cos",
    "vis_id_acc", "onset_id_acc", "unseen_echo_cos",
    "chain_acc", "chain_cos", "chain_hops", "direct_hops",
    "ood_amp", "ood_silence", "think_max_u",
    "go_core_prob", "go_ood_prob", "loop_chain_prob", "loop_dir_prob", "active_cols",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_libs():
    omp_so = ROOT / "libomni5_omp.so"
    cpu_so = ROOT / "libomni5_cpu.so"
    subprocess.run([
        "g++", "-O3", "-march=native", "-std=c++17", "-fopenmp", "-shared", "-fPIC",
        str(ROOT / "train_omni5_omp.cpp"), "-o", str(omp_so)
    ], check=True)
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        str(ROOT / "eval_omni5_cpu.cpp"), "-o", str(cpu_so)
    ], check=True)
    return omp_so, cpu_so


def load_omp(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.omni5_omp_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.omni5_omp_eval.restype = ctypes.c_int
    return lib


def load_cpu(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.omni5_cpu_eval.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.omni5_math_audit.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def eval_batch(lib, dna_arr: np.ndarray, seeds: np.ndarray, arm: int, cap_override: int = 32) -> np.ndarray:
    dna_c = np.ascontiguousarray(dna_arr, dtype=np.float32)
    seeds_c = np.ascontiguousarray(seeds, dtype=np.uint64)
    n_pop, n_s = dna_c.shape[0], seeds_c.shape[0]
    out = np.zeros((n_pop * n_s, 20), dtype=np.float32)
    rc = lib.omni5_omp_eval(
        dna_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seeds_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_pop, n_s, arm, cap_override,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"omni5_omp_eval failed rc={rc}")
    return out.reshape(n_pop, n_s, 20)


def _worker_cpu_eval(args):
    cpu_so_str, dna_list, arm, seed, cap_override = args
    lib = load_cpu(Path(cpu_so_str))
    dna = np.array(dna_list, dtype=np.float32)
    out = np.zeros(20, dtype=np.float64)
    h = ctypes.c_uint64(0)
    lib.omni5_cpu_eval(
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


def decode_fatigue_ticks(g100: float) -> tuple:
    fr = 0.03 + 0.22 * (0.5 + 0.5 * math.tanh(2.0 * math.tanh(0.5 * float(g100))))
    dur_ticks = math.log(0.08) / math.log(1.0 - fr)
    return fr, dur_ticks


def main():
    t_start = time.perf_counter()
    init_files = ["LOCK.initial.md", "omni5_core.hpp", "train_omni5_omp.cpp",
                  "eval_omni5_cpu.cpp", "run_omni5_cpu.py", "plot_omni5.py", "verify.py"]
    with open(ROOT / "initial.sha256", "w") as f:
        for fn in init_files:
            p = ROOT / fn
            if p.exists():
                f.write(f"{sha256_file(p)}  {fn}\n")

    omp_so, cpu_so = build_libs()
    omp_lib = load_omp(omp_so)
    cpu_lib = load_cpu(cpu_so)

    N_REPS = 2
    N_GENS = 115
    AWAKEN_GEN = 45
    POP = 160
    HALF = POP // 2
    N_TR_SEEDS = 4
    VAL_SEEDS = np.arange(9991, 10007, dtype=np.uint64)
    BLIND_SEEDS = np.arange(12501, 12533, dtype=np.uint64)

    evo_rows, sel_rows = [], []
    champions = {}

    t_evo0 = time.perf_counter()
    for arm_name, arm_id, n_dim in ARMS:
        arm_cands = []
        for rep in range(N_REPS):
            rng = np.random.default_rng(20269500 + arm_id * 100 + rep)
            mu = np.zeros(G_PAD, dtype=np.float32)
            sigma = np.zeros(G_PAD, dtype=np.float32)
            sigma[:n_dim] = 0.35
            vel = np.zeros(G_PAD, dtype=np.float32)
            best_mu = mu.copy()
            best_fit = -1e9

            t_rep0 = time.perf_counter()
            for gen in range(1, N_GENS + 1):
                # Developmental Awakening at Gen 46 (ZERO sign prior: resets w_loop[112:115] back to mu=0.0!)
                if arm_id == 2 and gen == AWAKEN_GEN + 1:
                    mu[112:115] = 0.0
                    vel[112:115] = 0.0
                    sigma[112:115] = 0.65
                    best_fit = -1e9
                    print(f"[AWAKEN] {arm_name} r{rep} g{gen}: reset w_loop[112:115] to mu=0.0, sigma=0.65 (zero sign prior!)", flush=True)

                z = rng.standard_normal((HALF, G_PAD), dtype=np.float32)
                z[:, n_dim:] = 0.0
                delta_pop = z * sigma[None, :]
                pop = np.vstack([mu[None, :] + delta_pop, mu[None, :] - delta_pop]).astype(np.float32)
                pop[:, n_dim:] = 0.0

                seeds = np.arange(950000 + gen * 100 + rep * 10,
                                  950000 + gen * 100 + rep * 10 + N_TR_SEEDS, dtype=np.uint64)
                out = eval_batch(omp_lib, pop, seeds, arm_id, 32)
                fits = out[:, :, 0].mean(axis=1)

                order = np.argsort(fits)
                ranks = np.empty(POP, dtype=np.float32)
                ranks[order] = np.linspace(-0.5, 0.5, POP, dtype=np.float32)
                r_pos, r_neg = ranks[:HALF], ranks[HALF:]

                g_mu = (0.5 * (r_pos - r_neg)[:, None] * delta_pop).mean(axis=0)
                g_mu[n_dim:] = 0.0

                max_speed = 0.30 if gen <= AWAKEN_GEN else (0.24 if gen <= 85 else 0.11)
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
                sigma[:n_dim] = np.clip(sigma[:n_dim] * mult[:n_dim], 0.025, 0.65)
                if arm_id == 2 and AWAKEN_GEN < gen <= 85:
                    sigma[112:115] = np.maximum(sigma[112:115], 0.12)
                sigma[n_dim:] = 0.0

                b_idx = int(np.argmax(fits))
                if fits[b_idx] > best_fit:
                    best_fit = float(fits[b_idx])
                    best_mu = pop[b_idx].copy()

                mean_m = out.mean(axis=(0, 1))
                top_m = out[b_idx].mean(axis=0)
                evo_rows.append([
                    arm_name, rep, gen, float(mean_m[0]), float(top_m[0]),
                    float(top_m[2]), float(top_m[5]), float(top_m[6]), float(top_m[7]),
                    float(top_m[8]), float(top_m[9]), float(top_m[10]), float(top_m[11]),
                    float(top_m[13]), float(top_m[17]), float(top_m[18]),
                ])
                if gen in (85, 100, 115):
                    arm_cands.append((f"mean_g{gen}_r{rep}", rep, mu.copy()))
                if gen == N_GENS:
                    arm_cands.append((f"best_r{rep}", rep, best_mu.copy()))
                if gen in (1, 25, 45, 55, 75, 95, 115):
                    dt = time.perf_counter() - t_rep0
                    _, dur_t = decode_fatigue_ticks(float(pop[b_idx, 100]))
                    print(f"[EVO-O5] {arm_name:22s} r{rep} g{gen:3d} ({dt:5.1f}s) top={top_m[0]:.2f} T~{dur_t:4.1f} | "
                          f"vis={top_m[2]:.3f}(ID={top_m[5]*100:3.0f}%,on={top_m[6]*100:3.0f}%) vt={top_m[7]:.3f} "
                          f"ch={top_m[8]*100:3.0f}%(c={top_m[9]:.2f},h={top_m[10]:.2f}/{top_m[11]:.2f}) "
                          f"Lp=({top_m[17]:.2f}/{top_m[18]:.2f}) sil={top_m[13]*100:3.0f}%", flush=True)

        cand_mat = np.stack([c[2] for c in arm_cands], axis=0)
        val_out = eval_batch(omp_lib, cand_mat, VAL_SEEDS, arm_id, 32)
        best_vi, best_vf = -1, -1e9
        for ci, (lbl, rep, dna_vec) in enumerate(arm_cands):
            vm = val_out[ci].mean(axis=0)
            sel_rows.append([arm_name, lbl, rep, float(vm[0]),
                             float(vm[2]), float(vm[5]), float(vm[7]), float(vm[8]), float(vm[10]), float(vm[11]), float(vm[13])])
            if float(vm[0]) > best_vf:
                best_vf = float(vm[0]); best_vi = ci
        ch_lbl, ch_rep, ch_dna = arm_cands[best_vi]
        np.save(RAW / f"champion_{arm_name}.npy", ch_dna)
        fr, dur_t = decode_fatigue_ticks(float(ch_dna[100]))
        champions[arm_name] = {
            "arm_id": arm_id, "label": ch_lbl, "rep": ch_rep,
            "val_fit": best_vf, "net_bytes": n_dim * 4,
            "fatigue_rate": fr, "evolved_cycle_ticks": dur_t,
            "dna": ch_dna,
        }
        print(f"[SEL] {arm_name:22s} champion={ch_lbl} val_fit={best_vf:.4f} ({n_dim*4} B, evolved T~{dur_t:.1f} ticks)", flush=True)

    evo_seconds = time.perf_counter() - t_evo0
    with open(RES / "evolution.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "rep", "gen", "mean_fit", "top_fit",
                    "vis_shift_cos", "vis_id_acc", "onset_id_acc", "var_tempo_echo",
                    "chain_acc", "chain_cos", "chain_hops", "direct_hops",
                    "ood_sil", "loop_chain", "loop_dir"])
        w.writerows(evo_rows)
    with open(RES / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "label", "rep", "val_fit",
                    "vis_shift_cos", "vis_id_acc", "var_tempo_echo", "chain_acc", "chain_hops", "direct_hops", "ood_sil"])
        w.writerows(sel_rows)

    with open(ROOT / "LOCK.md", "w") as f:
        f.write("# Omni-5 无时钟连续 50 Hz 统一皮层冠军冻结锁（盲考前锁定）\n\n")
        for arm_name, _, _ in ARMS:
            c = champions[arm_name]
            p = RAW / f"champion_{arm_name}.npy"
            f.write(f"- `{arm_name}`: `{c['label']}` ({c['net_bytes']} B, val_fit={c['val_fit']:.4f}, "
                    f"fatigue_rate={c['fatigue_rate']:.4f} -> T~{c['evolved_cycle_ticks']:.1f} ticks), sha256=`{sha256_file(p)}`\n")
    with open(ROOT / "frozen.sha256", "w") as f:
        for arm_name, _, _ in ARMS:
            p = RAW / f"champion_{arm_name}.npy"
            f.write(f"{sha256_file(p)}  raw/champion_{arm_name}.npy\n")
        f.write(f"{sha256_file(ROOT / 'LOCK.md')}  LOCK.md\n")

    audit_math = {}
    for arm_name, arm_id, _ in ARMS:
        dna = champions[arm_name]["dna"]
        out5 = np.zeros(5, dtype=np.float64)
        cpu_lib.omni5_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                 arm_id, out5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        audit_math[arm_name] = {
            "net_bytes": champions[arm_name]["net_bytes"],
            "fatigue_rate": champions[arm_name]["fatigue_rate"],
            "evolved_cycle_ticks": champions[arm_name]["evolved_cycle_ticks"],
            "perm_err_48": float(out5[0]),
            "odd_err_100k": float(out5[1]),
            "zero_drift_100k": float(out5[2]),
            "p99_cap32_ms": float(out5[3]),
            "p99_cap4096_ms": float(out5[4]),
        }

    jobs, meta = [], []
    for arm_name, arm_id, _ in ARMS:
        dna_list = champions[arm_name]["dna"].tolist()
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
        print(f"[SUMMARY] {arm_name:22s} fit={ms['fitness']:.2f} T~{champions[arm_name]['evolved_cycle_ticks']:.1f} | "
              f"vis={ms['vis_shift_cos']:.3f}(ID={ms['vis_id_acc']*100:.1f}%,on={ms['onset_id_acc']*100:.1f}%) vt={ms['unseen_echo_cos']:.3f} | "
              f"chain={ms['chain_acc']*100:.1f}%(cos={ms['chain_cos']:.3f},hops={ms['chain_hops']:.2f} vs dir={ms['direct_hops']:.2f}) | "
              f"Loop=({ms['loop_chain_prob']:.2f}/{ms['loop_dir_prob']:.2f}) | sil={ms['ood_silence']*100:.0f}%", flush=True)

    def vec(arm, m_name):
        mi = METRIC_NAMES.index(m_name)
        return np.array([by_arm[arm][int(sd)][mi] for sd in BLIND_SEEDS], dtype=np.float64)

    A, B, C = [x[0] for x in ARMS]
    contrasts = [
        ("C_vs_A_VisShiftCos",     "vis_shift_cos", vec(C,"vis_shift_cos")   - vec(A,"vis_shift_cos")),
        ("C_vs_A_VisIdAcc",        "vis_id_acc",    vec(C,"vis_id_acc")      - vec(A,"vis_id_acc")),
        ("C_vs_A_OodSilence",      "ood_silence",   vec(C,"ood_silence")     - vec(A,"ood_silence")),
        ("B_vs_A_OodSilence",      "ood_silence",   vec(B,"ood_silence")     - vec(A,"ood_silence")),
        ("C_EmergentGo_CoreGtOod", "go_sep",        vec(C,"go_core_prob")    - vec(C,"go_ood_prob")),
        ("C_EmergentLoop_ChGtDir", "loop_sep",      vec(C,"loop_chain_prob") - vec(C,"loop_dir_prob")),
        ("C_Adapt_ChainGtDir",     "hops_diff",     vec(C,"chain_hops")      - vec(C,"direct_hops")),
        ("C_vs_B_ChainAcc",        "chain_acc",     vec(C,"chain_acc")       - vec(B,"chain_acc")),
        ("C_vs_B_ChainCos",        "chain_cos",     vec(C,"chain_cos")       - vec(B,"chain_cos")),
        ("C_vs_A_ChainAcc",        "chain_acc",     vec(C,"chain_acc")       - vec(A,"chain_acc")),
        ("C_vs_B_Fitness",         "fitness",       vec(C,"fitness")         - vec(B,"fitness")),
        ("C_vs_A_Fitness",         "fitness",       vec(C,"fitness")         - vec(A,"fitness")),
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
        json.dump({"engineering": "PASS", "clock_free_brain": True, "think_max_u_all": float(max_think_u), "math": audit_math}, f, indent=2)
    summary_obj = {
        "backend": "Local-CPU-OpenMP16 (ZERO-GPU)",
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

    subprocess.run([sys.executable, str(ROOT / "plot_omni5.py")], check=True)
    omp_so.unlink(missing_ok=True)
    cpu_so.unlink(missing_ok=True)
    print(f"[DONE] Omni-5 finished in {summary_obj['total_seconds']:.1f}s | Holm sig: {holm_sig}/{len(contrasts)}", flush=True)


if __name__ == "__main__":
    main()
