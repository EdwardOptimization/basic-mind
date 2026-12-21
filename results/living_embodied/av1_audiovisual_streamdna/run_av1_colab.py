import ctypes
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

G_PAD = 76
ARM_NAMES = ["A_Soft_Fix8", "B_Soft_GrowMyelin", "C_DivEps0_Fix8", "D_DivEps0_GrowMyelin"]
ARM_NET_BYTES = [280, 292, 284, 296]

def make_life_result_struct(real_ctype):
    class LifeResult(ctypes.Structure):
        _fields_ = [
            ("fitness", real_ctype),
            ("mastered_match", real_ctype),
            ("mastered_cos", real_ctype),
            ("mastered_amp", real_ctype),
            ("unseen_amp", real_ctype),
            ("unseen_silence_rate", real_ctype),
            ("act_mastered", real_ctype),
            ("act_uncertain", real_ctype),
            ("act_unseen", real_ctype),
            ("rho_mastered", real_ctype),
            ("rho_uncertain", real_ctype),
            ("rho_unseen", real_ctype),
            ("active_cols_p3", real_ctype),
            ("myelin_mastered", real_ctype),
            ("myelin_uncertain", real_ctype),
            ("retain_match_p4", real_ctype),
            ("new_match_p4", real_ctype),
            ("injured_before_heal", real_ctype),
            ("injured_after_heal", real_ctype),
            ("active_cols_end", real_ctype),
            ("concept_act", real_ctype * 7),
            ("concept_rho", real_ctype * 7),
            ("concept_amp", real_ctype * 7),
            ("concept_match", real_ctype * 7),
            ("trace_hash", ctypes.c_uint64),
        ]
    return LifeResult

LifeResultF32 = make_life_result_struct(ctypes.c_float)
LifeResultF64 = make_life_result_struct(ctypes.c_double)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def exact_auroc(pos_vals, neg_vals):
    pos = np.asarray(pos_vals, dtype=np.float64)
    neg = np.asarray(neg_vals, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(wins / (len(pos) * len(neg)))

def exact_paired_wilcoxon(x, y):
    # Exact two-sided paired Wilcoxon signed-rank with zero removal and mid-ranks
    d = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    nz = d[np.abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0, 0
    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    ranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    # Double ranks for integer DP
    r2 = [int(round(2.0 * r)) for r in ranks]
    S_max = sum(r2)
    W_pos = sum(r2[k] for k in range(n) if nz[k] > 0)
    W_obs = min(W_pos, S_max - W_pos)
    dp = np.zeros(S_max + 1, dtype=np.float64)
    dp[0] = 1.0
    for rv in r2:
        dp[rv:] += dp[:-rv]
    total = float(2 ** n)
    p = min(1.0, 2.0 * float(np.sum(dp[:W_obs + 1])) / total)
    return p, n

def holm_adjust(pvals):
    m = len(pvals)
    idx = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, pvals[i] * (m - rank))
        running_max = max(running_max, val)
        adj[i] = running_max
    return adj

def compile_libs(work_dir):
    # Detect GPU arch
    arch_flag = ""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0].strip()
        major, minor = out.split(".")
        arch_flag = f"-arch=sm_{major}{minor}"
    except Exception as e:
        print("Arch detect fallback:", e)
    cmd_gpu = [
        "nvcc", "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
        *( [arch_flag] if arch_flag else [] ),
        str(work_dir / "train_gpu.cu"), "-o", str(work_dir / "libav_gpu.so"),
    ]
    print("Compiling GPU:", " ".join(cmd_gpu), flush=True)
    subprocess.check_call(cmd_gpu)

    cmd_cpu = [
        "g++", "-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off",
        "-shared", "-fPIC", "-DAV_USE_DOUBLE",
        str(work_dir / "eval_cpu.cpp"), "-o", str(work_dir / "libav_cpu.so"),
    ]
    print("Compiling CPU FP64:", " ".join(cmd_cpu), flush=True)
    subprocess.check_call(cmd_cpu)

def init_centers(seed_base):
    # Shared 4 arms x 2 reps orthogonal W initialization (same discipline as R4b/R5)
    centers = np.zeros((4, 2, G_PAD), dtype=np.float64)
    for rep in range(2):
        rng = np.random.default_rng(seed_base + rep)
        core = rng.normal(0.0, 0.35, size=56)
        M = np.eye(2) + rng.normal(0.0, 0.60, size=(2, 2))
        Q, R = np.linalg.qr(M)
        Q = Q * np.sign(np.where(np.diag(R) == 0, 1.0, np.diag(R)))
        if np.linalg.det(Q) < 0:
            Q[:, 1] *= -1.0
        W0 = np.clip(1.25 * Q, -1.9, 1.9)
        W_gene = 2.0 * np.arctanh(W0 / 2.0).ravel()
        U0 = np.clip(rng.normal(0.0, 0.30, size=6), -0.85, 0.85)
        U_gene = np.arctanh(U0)
        alpha_gene = np.array([0.5, 0.5], dtype=np.float64)
        v_gene = rng.normal(0.0, 0.35, size=2)
        extra = rng.normal(0.0, 0.35, size=4)
        base = np.zeros(G_PAD, dtype=np.float64)
        base[0:56] = core
        base[56:60] = W_gene
        base[60:66] = U_gene
        base[66:68] = alpha_gene
        base[68:70] = v_gene
        base[70:74] = extra
        for arm in range(4):
            centers[arm, rep] = base.copy()
    return centers

def eval_gpu(lib_gpu, dnas_f32, arms_i32, seeds_u64, full_blind=0, cap=16, freeze=0, shuf=0):
    n = len(arms_i32)
    out = (LifeResultF32 * n)()
    dnas_c = np.ascontiguousarray(dnas_f32, dtype=np.float32)
    arms_c = np.ascontiguousarray(arms_i32, dtype=np.int32)
    seeds_c = np.ascontiguousarray(seeds_u64, dtype=np.uint64)
    lib_gpu.av_gpu_eval_batch(
        dnas_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arms_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        seeds_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_int(n), ctypes.c_int(full_blind), ctypes.c_int(cap),
        ctypes.c_int(freeze), ctypes.c_int(shuf), out
    )
    return out

def eval_cpu(lib_cpu, dnas_f32, arms_i32, seeds_u64, full_blind=0, cap=16, freeze=0, shuf=0):
    n = len(arms_i32)
    out = (LifeResultF64 * n)()
    dnas_c = np.ascontiguousarray(dnas_f32, dtype=np.float32)
    arms_c = np.ascontiguousarray(arms_i32, dtype=np.int32)
    seeds_c = np.ascontiguousarray(seeds_u64, dtype=np.uint64)
    lib_cpu.av_cpu_eval_batch(
        dnas_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        arms_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        seeds_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_int(n), ctypes.c_int(full_blind), ctypes.c_int(cap),
        ctypes.c_int(freeze), ctypes.c_int(shuf), out
    )
    return out

def main():
    work_dir = Path(__file__).resolve().parent
    (work_dir / "raw").mkdir(exist_ok=True)
    (work_dir / "results").mkdir(exist_ok=True)
    (work_dir / "figures").mkdir(exist_ok=True)

    t_start = time.monotonic()
    compile_libs(work_dir)
    lib_gpu = ctypes.CDLL(str(work_dir / "libav_gpu.so"))
    lib_cpu = ctypes.CDLL(str(work_dir / "libav_cpu.so"))
    assert lib_gpu.av_sizeof_result() == ctypes.sizeof(LifeResultF32), "F32 struct mismatch"
    assert lib_cpu.av_cpu_sizeof_result() == ctypes.sizeof(LifeResultF64), "F64 struct mismatch"

    # Initial hash lock before any simulation
    with open(work_dir / "initial.sha256", "w") as f:
        for fn in ["LOCK.initial.md", "av_core.hpp", "train_gpu.cu", "eval_cpu.cpp", "run_av1_colab.py"]:
            if (work_dir / fn).exists():
                f.write(f"{sha256_file(work_dir / fn)}  {fn}\n")

    # ===== 1. Pre-flight GPU vs CPU FP64 Parity & Math Gate =====
    centers = init_centers(60000)
    parity_dnas = np.stack([centers[a, 0] for a in range(4)], axis=0).astype(np.float32)
    parity_arms = np.arange(4, dtype=np.int32)
    parity_seeds = np.array([71234, 71235, 71236, 71237], dtype=np.uint64)
    r_gpu = eval_gpu(lib_gpu, parity_dnas, parity_arms, parity_seeds, full_blind=0, cap=16)
    r_cpu = eval_cpu(lib_cpu, parity_dnas, parity_arms, parity_seeds, full_blind=0, cap=16)
    max_parity_diff = max(abs(float(r_gpu[i].fitness) - float(r_cpu[i].fitness)) for i in range(4))
    print(f"[GATE] Pre-flight GPU vs CPU FP64 max fitness diff: {max_parity_diff:.3e}", flush=True)
    assert max_parity_diff < 5e-3, f"Parity diff too high: {max_parity_diff}"

    # ===== 2. Colab GPU Evolution (4 arms x 2 reps x 128 pairs x 4 worlds = 8,192 lives/gen x 100 gens = 819,200 lives) =====
    N_GENS = 100
    N_PAIRS = 128
    N_POP = 2 * N_PAIRS # 256
    N_WORLDS = 4        # 4 arms x 2 reps x 256 x 4 = 8,192 lives/gen!
    lib_gpu.av_gpu_init(ctypes.c_int(4 * 2 * N_POP * N_WORLDS))

    # Adam state per (arm, rep)
    m_adam = np.zeros_like(centers)
    v_adam = np.zeros_like(centers)
    lr = 0.08
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    candidates = {a: [] for a in range(4)} # (label, rep, dna_f32)
    best_draw_score = np.full((4, 2), -1e9, dtype=np.float64)
    best_draw_dna = np.zeros((4, 2, G_PAD), dtype=np.float32)
    best_draw_gen = np.zeros((4, 2), dtype=np.int32)

    evo_rows = []
    rng_evo = np.random.default_rng(61000)
    t_evo0 = time.monotonic()

    for gen in range(1, N_GENS + 1):
        sigma = 0.35 + (0.08 - 0.35) * ((gen - 1) / (N_GENS - 1))
        # Shared mirrored noise across all 4 arms per rep!
        eps_half = rng_evo.normal(0.0, 1.0, size=(2, N_PAIRS, G_PAD))
        world_seeds = np.array([10000 + gen * 16 + w for w in range(N_WORLDS)], dtype=np.uint64)

        total_lives = 4 * 2 * N_POP * N_WORLDS
        batch_dnas = np.empty((total_lives, G_PAD), dtype=np.float32)
        batch_arms = np.empty(total_lives, dtype=np.int32)
        batch_seeds = np.empty(total_lives, dtype=np.uint64)

        idx = 0
        pop_dnas = np.empty((4, 2, N_POP, G_PAD), dtype=np.float32)
        for arm in range(4):
            for rep in range(2):
                c = centers[arm, rep]
                pos = c[None, :] + sigma * eps_half[rep]
                neg = c[None, :] - sigma * eps_half[rep]
                pop = np.concatenate([pos, neg], axis=0).astype(np.float32)
                pop_dnas[arm, rep] = pop
                for p in range(N_POP):
                    for w in range(N_WORLDS):
                        batch_dnas[idx] = pop[p]
                        batch_arms[idx] = arm
                        batch_seeds[idx] = world_seeds[w]
                        idx += 1

        tg0 = time.monotonic()
        res_gpu = eval_gpu(lib_gpu, batch_dnas, batch_arms, batch_seeds, full_blind=0, cap=16)
        tg1 = time.monotonic()
        dt = tg1 - tg0

        # Unpack & PGPE Rank-Adam update
        fits = np.array([res_gpu[i].fitness for i in range(total_lives)], dtype=np.float64)
        matches = np.array([res_gpu[i].mastered_match for i in range(total_lives)], dtype=np.float64)
        unseen_amps = np.array([res_gpu[i].unseen_amp for i in range(total_lives)], dtype=np.float64)
        act_cols = np.array([res_gpu[i].active_cols_p3 for i in range(total_lives)], dtype=np.float64)

        fits = fits.reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)
        matches = matches.reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)
        unseen_amps = unseen_amps.reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)
        act_cols = act_cols.reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)

        for arm in range(4):
            for rep in range(2):
                f_pop = fits[arm, rep]
                # Centered rank transformation
                order = np.argsort(f_pop)
                ranks = np.empty(N_POP, dtype=np.float64)
                ranks[order] = np.linspace(-0.5, 0.5, N_POP)
                r_pos = ranks[:N_PAIRS]
                r_neg = ranks[N_PAIRS:]
                grad = np.mean((r_pos - r_neg)[:, None] * eps_half[rep], axis=0) / max(sigma, 1e-6)
                # Adam ascent
                m_adam[arm, rep] = beta1 * m_adam[arm, rep] + (1.0 - beta1) * grad
                v_adam[arm, rep] = beta2 * v_adam[arm, rep] + (1.0 - beta2) * (grad * grad)
                m_hat = m_adam[arm, rep] / (1.0 - beta1 ** gen)
                v_hat = v_adam[arm, rep] / (1.0 - beta2 ** gen)
                centers[arm, rep] += lr * m_hat / (np.sqrt(v_hat) + eps_adam)

                bi = int(np.argmax(f_pop))
                if gen >= 51 and f_pop[bi] > best_draw_score[arm, rep]:
                    best_draw_score[arm, rep] = f_pop[bi]
                    best_draw_dna[arm, rep] = pop_dnas[arm, rep, bi].copy()
                    best_draw_gen[arm, rep] = gen

                if gen in (60, 80, 100):
                    candidates[arm].append((f"mean_g{gen}_r{rep}", rep, centers[arm, rep].astype(np.float32).copy()))

                evo_rows.append({
                    "gen": gen, "arm": ARM_NAMES[arm], "rep": rep, "sigma": sigma,
                    "mean_fit": float(f_pop.mean()), "best_fit": float(f_pop[bi]),
                    "mean_match": float(matches[arm, rep].mean()),
                    "best_match": float(matches[arm, rep, bi]),
                    "mean_unseen_amp": float(unseen_amps[arm, rep].mean()),
                    "mean_active_cols": float(act_cols[arm, rep].mean()),
                    "sec": dt,
                })

        if gen % 10 == 0 or gen == 1:
            msg = f"Gen {gen:3d}/{N_GENS} ({dt:.2f}s) | " + " | ".join(
                f"{['A','B','C','D'][a]}:fit={fits[a].mean():.3f}/m={matches[a].mean():.3f}/ua={unseen_amps[a].mean():.3f}"
                for a in range(4)
            )
            print(msg, flush=True)

    evo_total_sec = time.monotonic() - t_evo0
    print(f"[EVO] 819,200 lives finished in {evo_total_sec:.1f}s ({819200*4750/evo_total_sec/1e6:.2f} M ticks/s)", flush=True)

    for arm in range(4):
        for rep in range(2):
            candidates[arm].append((f"bestdraw_g{best_draw_gen[arm, rep]}_r{rep}", rep, best_draw_dna[arm, rep].copy()))

    with open(work_dir / "results" / "evolution.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(evo_rows[0].keys()))
        w.writeheader()
        w.writerows(evo_rows)

    # ===== 3. Independent Native FP64 Validation Selection (seeds 8217..8224) =====
    val_seeds = np.arange(8217, 8225, dtype=np.uint64)
    sel_rows = []
    champions = {}
    for arm in range(4):
        best_val = -1e9
        best_cand = None
        for label, rep, dna in candidates[arm]:
            dnas = np.repeat(dna[None, :], len(val_seeds), axis=0)
            arms = np.full(len(val_seeds), arm, dtype=np.int32)
            res = eval_cpu(lib_cpu, dnas, arms, val_seeds, full_blind=0, cap=16)
            v_fit = float(np.mean([r.fitness for r in res]))
            v_match = float(np.mean([r.mastered_match for r in res]))
            v_uamp = float(np.mean([r.unseen_amp for r in res]))
            v_sil = float(np.mean([r.unseen_silence_rate for r in res]))
            sel_rows.append({
                "arm": ARM_NAMES[arm], "label": label, "rep": rep,
                "val_fit": v_fit, "val_match": v_match, "val_unseen_amp": v_uamp, "val_silence": v_sil
            })
            if v_fit > best_val:
                best_val = v_fit
                best_cand = (label, rep, dna.copy(), v_fit)
        champions[arm] = best_cand
        np.savez(work_dir / "raw" / f"champion_arm{arm}.npz", dna=best_cand[2], arm=arm, label=best_cand[0])
        print(f"[SELECT FP64] {ARM_NAMES[arm]} -> {best_cand[0]} val_fit={best_cand[3]:.4f}", flush=True)

    with open(work_dir / "results" / "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sel_rows[0].keys()))
        w.writeheader()
        w.writerows(sel_rows)

    # Freeze LOCK.md & frozen.sha256 BEFORE blind seeds 8101..8132!
    with open(work_dir / "LOCK.md", "w") as f:
        f.write("# AV-1 冻结冠军锁（解封盲种 8101..8132 前写入）\n\n")
        for arm in range(4):
            lbl, rep, dna, vf = champions[arm]
            h = sha256_file(work_dir / "raw" / f"champion_arm{arm}.npz")
            f.write(f"- **{ARM_NAMES[arm]}** ({ARM_NET_BYTES[arm]} B): `{lbl}` (rep {rep}), val_fit={vf:.6f}, sha256=`{h}`\n")
    with open(work_dir / "frozen.sha256", "w") as f:
        f.write(f"{sha256_file(work_dir / 'LOCK.md')}  LOCK.md\n")
        for arm in range(4):
            fn = f"raw/champion_arm{arm}.npz"
            f.write(f"{sha256_file(work_dir / fn)}  {fn}\n")

    # ===== 4. Math Invariant Audit (FP64) on All 4 Frozen Champions =====
    math_audit = {}
    for arm in range(4):
        dna = champions[arm][2]
        metrics = (ctypes.c_double * 5)()
        lib_cpu.av_cpu_math_audit(
            dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(arm), metrics
        )
        # GPU vs CPU FP64 parity on champion
        r_g = eval_gpu(lib_gpu, dna[None, :], np.array([arm], dtype=np.int32), np.array([8217], dtype=np.uint64), 0, 16)
        r_c = eval_cpu(lib_cpu, dna[None, :], np.array([arm], dtype=np.int32), np.array([8217], dtype=np.uint64), 0, 16)
        g_diff = abs(float(r_g[0].fitness) - float(r_c[0].fitness))
        math_audit[ARM_NAMES[arm]] = {
            "net_bytes": ARM_NET_BYTES[arm],
            "max_perm_err_48": float(metrics[0]),
            "max_odd_err_100k": float(metrics[1]),
            "max_zero_drift_100k": float(metrics[2]),
            "rest_silence_amp": float(metrics[3]),
            "p99_tick_ms": float(metrics[4]),
            "gpu_vs_fp64_fit_diff": g_diff,
        }
        print(f"[AUDIT] {ARM_NAMES[arm]}: perm={metrics[0]:.2e}, odd={metrics[1]:.2e}, zero={metrics[2]:.2e}, rest={metrics[3]:.2e}, p99={metrics[4]:.5f}ms, gpu_diff={g_diff:.2e}", flush=True)
        assert metrics[0] < 1e-12 and metrics[1] == 0.0 and metrics[2] == 0.0 and metrics[3] == 0.0 and metrics[4] < 0.2

    # ===== 5. Sealed 32-Seed Native FP64 Blind Exam (8101..8132) =====
    blind_seeds = np.arange(8101, 8133, dtype=np.uint64)
    eval_specs = [
        ("A_Soft_Fix8",          0, champions[0][2], 8,  0, 0),
        ("B_Soft_GrowMyelin",    1, champions[1][2], 16, 0, 0),
        ("C_DivEps0_Fix8",       2, champions[2][2], 8,  0, 0),
        ("D_DivEps0_GrowMyelin", 3, champions[3][2], 16, 0, 0),
        ("D_NoPlastic",          3, champions[3][2], 16, 1, 0),
        ("D_ShuffledDemo",       3, champions[3][2], 16, 0, 1),
        ("B_M32",                1, champions[1][2], 32, 0, 0),
        ("D_M32",                3, champions[3][2], 32, 0, 0),
    ]

    blind_rows = []
    per_spec_data = {}
    for name, arm, dna, cap, frz, shf in eval_specs:
        dnas = np.repeat(dna[None, :], len(blind_seeds), axis=0)
        arms = np.full(len(blind_seeds), arm, dtype=np.int32)
        res = eval_cpu(lib_cpu, dnas, arms, blind_seeds, full_blind=1, cap=cap, freeze=frz, shuf=shf)
        rows_s = []
        for i, sd in enumerate(blind_seeds):
            r = res[i]
            # Per-seed exact AUROC (Zone 1 [0,rho] vs Zone 3 >1 via total_act; Zone 1 vs Zone 2 [rho,1] via weighted_mastery)
            c_act = [float(r.concept_act[k]) for k in range(7)]
            c_rho = [float(r.concept_rho[k]) for k in range(7)]
            auroc_unseen_act = exact_auroc(c_act[0:4], c_act[5:7])
            auroc_uncert_rho = exact_auroc(c_rho[0:4], [c_rho[4]])
            auroc_3zone_mean = 0.5 * (auroc_unseen_act + auroc_uncert_rho)
            row = {
                "arm": name, "seed": int(sd),
                "fitness": float(r.fitness),
                "mastered_match": float(r.mastered_match),
                "mastered_cos": float(r.mastered_cos),
                "mastered_amp": float(r.mastered_amp),
                "unseen_amp": float(r.unseen_amp),
                "unseen_silence_rate": float(r.unseen_silence_rate),
                "act_mastered": float(r.act_mastered),
                "act_uncertain": float(r.act_uncertain),
                "act_unseen": float(r.act_unseen),
                "rho_mastered": float(r.rho_mastered),
                "rho_uncertain": float(r.rho_uncertain),
                "rho_unseen": float(r.rho_unseen),
                "auroc_unseen_act": auroc_unseen_act,
                "auroc_uncert_rho": auroc_uncert_rho,
                "auroc_3zone": auroc_3zone_mean,
                "active_cols_p3": float(r.active_cols_p3),
                "active_cols_end": float(r.active_cols_end),
                "myelin_mean": float(r.myelin_mastered),
                "retain_match_p4": float(r.retain_match_p4),
                "new_match_p4": float(r.new_match_p4),
                "retain_ratio_p4": float(r.retain_match_p4 / max(float(r.mastered_match), 1e-6)),
                "injured_before": float(r.injured_before_heal),
                "injured_after": float(r.injured_after_heal),
                "heal_gain": float(r.injured_after_heal - r.injured_before_heal),
                "trace_hash": int(r.trace_hash),
            }
            blind_rows.append(row)
            rows_s.append(row)
        per_spec_data[name] = rows_s
        print(
            f"[BLIND] {name:20s} | match={np.mean([x['mastered_match'] for x in rows_s]):.3f} "
            f"| cos={np.mean([x['mastered_cos'] for x in rows_s]):.3f} "
            f"| u_sil={np.mean([x['unseen_silence_rate'] for x in rows_s])*100:5.1f}% "
            f"| u_amp={np.mean([x['unseen_amp'] for x in rows_s]):.3f} "
            f"| AUROC_u={np.mean([x['auroc_unseen_act'] for x in rows_s]):.3f} "
            f"| AUROC_c={np.mean([x['auroc_uncert_rho'] for x in rows_s]):.3f} "
            f"| retP4={np.mean([x['retain_match_p4'] for x in rows_s]):.3f} "
            f"| newP4={np.mean([x['new_match_p4'] for x in rows_s]):.3f} "
            f"| heal={np.mean([x['injured_before'] for x in rows_s]):.3f}->{np.mean([x['injured_after'] for x in rows_s]):.3f} "
            f"| cols={np.mean([x['active_cols_p3'] for x in rows_s]):.1f}->{np.mean([x['active_cols_end'] for x in rows_s]):.1f}",
            flush=True
        )

    with open(work_dir / "results" / "blind_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(blind_rows[0].keys()))
        w.writeheader()
        w.writerows(blind_rows)

    # ===== 6. Single Global Holm Family (Exact Paired Wilcoxon) =====
    metrics_list = [
        "mastered_match", "unseen_silence_rate", "unseen_amp",
        "auroc_unseen_act", "auroc_uncert_rho",
        "retain_match_p4", "new_match_p4", "injured_after", "heal_gain"
    ]
    def vec(name, key):
        return np.array([r[key] for r in per_spec_data[name]], dtype=np.float64)

    contrasts = [
        ("Divisive_Main",   lambda k: 0.5*(vec("C_DivEps0_Fix8",k)+vec("D_DivEps0_GrowMyelin",k)) - 0.5*(vec("A_Soft_Fix8",k)+vec("B_Soft_GrowMyelin",k))),
        ("GrowMyelin_Main", lambda k: 0.5*(vec("B_Soft_GrowMyelin",k)+vec("D_DivEps0_GrowMyelin",k)) - 0.5*(vec("A_Soft_Fix8",k)+vec("C_DivEps0_Fix8",k))),
        ("Interaction",     lambda k: (vec("D_DivEps0_GrowMyelin",k)-vec("C_DivEps0_Fix8",k)) - (vec("B_Soft_GrowMyelin",k)-vec("A_Soft_Fix8",k))),
        ("D_vs_A",          lambda k: vec("D_DivEps0_GrowMyelin",k) - vec("A_Soft_Fix8",k)),
        ("D_vs_B",          lambda k: vec("D_DivEps0_GrowMyelin",k) - vec("B_Soft_GrowMyelin",k)),
        ("D_vs_C",          lambda k: vec("D_DivEps0_GrowMyelin",k) - vec("C_DivEps0_Fix8",k)),
        ("C_vs_A",          lambda k: vec("C_DivEps0_Fix8",k) - vec("A_Soft_Fix8",k)),
        ("D_vs_NoPlastic",  lambda k: vec("D_DivEps0_GrowMyelin",k) - vec("D_NoPlastic",k)),
        ("D_vs_Shuffled",   lambda k: vec("D_DivEps0_GrowMyelin",k) - vec("D_ShuffledDemo",k)),
        ("D_M32_vs_D",      lambda k: vec("D_M32",k) - vec("D_DivEps0_GrowMyelin",k)),
    ]

    holm_rows = []
    raw_ps = []
    for cname, fn in contrasts:
        for mk in metrics_list:
            diff = fn(mk)
            p, n_nz = exact_paired_wilcoxon(diff, np.zeros_like(diff))
            raw_ps.append(p)
            holm_rows.append({
                "contrast": cname, "metric": mk,
                "mean_diff": float(np.mean(diff)),
                "median_diff": float(np.median(diff)),
                "n_nonzero": int(n_nz),
                "p_raw": p,
            })
    p_adj = holm_adjust(raw_ps)
    for i, row in enumerate(holm_rows):
        row["p_holm"] = float(p_adj[i])
        row["sig_005"] = bool(p_adj[i] < 0.05)

    with open(work_dir / "results" / "paired_holm.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(holm_rows[0].keys()))
        w.writeheader()
        w.writerows(holm_rows)

    summary = {
        "evo_lives": int(N_GENS * 4 * 2 * N_POP * N_WORLDS),
        "evo_seconds": evo_total_sec,
        "total_seconds": time.monotonic() - t_start,
        "champions": {ARM_NAMES[a]: {"label": champions[a][0], "rep": int(champions[a][1]), "val_fit": float(champions[a][3]), "net_bytes": ARM_NET_BYTES[a]} for a in range(4)},
        "blind_summary": {},
        "holm_total": len(holm_rows),
        "holm_significant": sum(1 for r in holm_rows if r["sig_005"]),
    }
    for name, rows_s in per_spec_data.items():
        summary["blind_summary"][name] = {
            k: float(np.mean([x[k] for x in rows_s]))
            for k in [
                "fitness", "mastered_match", "mastered_cos", "mastered_amp",
                "unseen_amp", "unseen_silence_rate",
                "act_mastered", "act_uncertain", "act_unseen",
                "rho_mastered", "rho_uncertain", "rho_unseen",
                "auroc_unseen_act", "auroc_uncert_rho", "auroc_3zone",
                "active_cols_p3", "active_cols_end", "myelin_mean",
                "retain_match_p4", "new_match_p4", "injured_before", "injured_after", "heal_gain"
            ]
        }

    with open(work_dir / "results" / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(work_dir / "results" / "audit.json", "w") as f:
        json.dump({"engineering": "PASS", "math": math_audit}, f, indent=2)

    print(f"\n[DONE] AV-1 complete in {summary['total_seconds']:.1f}s | Holm sig: {summary['holm_significant']}/{summary['holm_total']}", flush=True)

if __name__ == "__main__":
    main()
