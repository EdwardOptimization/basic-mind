import ctypes
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path
import numpy as np

G_PAD = 80
ARM_NAMES = ["A_NoATP_Iso", "B_ATP_Iso", "C_NoATP_Subspace", "D_ATP_Subspace"]
ARM_NET_BYTES = [296, 296, 304, 304]

def make_res_struct(ct):
    class AV2CResult(ctypes.Structure):
        _fields_ = [
            ("fitness", ct),
            ("skill_raw", ct),
            ("seen_b1_retain", ct),
            ("seen_b2_match", ct),
            ("unseen_combo_match", ct),
            ("ood_amp", ct),
            ("ood_silence", ct),
            ("mean_atp", ct),
            ("mean_atp_remodel", ct),
            ("active_cols", ct),
            ("beta_anisotropy", ct),
            ("life36_mean_match", ct),
            ("life36_early12_retain", ct),
            ("life36_mastered_cnt", ct),
            ("life36_active_cols", ct),
            ("grid6x6_seen_match", ct),
            ("grid6x6_unseen_match", ct),
            ("trace_hash", ctypes.c_uint64),
        ]
    return AV2CResult

AV2CResultF32 = make_res_struct(ctypes.c_float)
AV2CResultF64 = make_res_struct(ctypes.c_double)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def exact_paired_wilcoxon(x, y):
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
    r2 = [int(round(2.0 * r)) for r in ranks]
    S_max = sum(r2)
    W_pos = sum(r2[k] for k in range(n) if nz[k] > 0)
    W_obs = min(W_pos, S_max - W_pos)
    dp = np.zeros(S_max + 1, dtype=np.float64)
    dp[0] = 1.0
    for rv in r2:
        dp[rv:] += dp[:-rv]
    return min(1.0, 2.0 * float(np.sum(dp[:W_obs + 1])) / float(2 ** n)), n

def holm_adjust(pvals):
    m = len(pvals)
    idx = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    rm = 0.0
    for rank, i in enumerate(idx):
        rm = max(rm, min(1.0, pvals[i] * (m - rank)))
        adj[i] = rm
    return adj

def compile_libs(wd):
    arch_flag = ""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0].strip()
        mj, mn = out.split(".")
        arch_flag = f"-arch=sm_{mj}{mn}"
    except Exception:
        pass
    cmd_g = ["nvcc", "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
             *([arch_flag] if arch_flag else []), str(wd / "train_av2c_gpu.cu"), "-o", str(wd / "libav2c_gpu.so")]
    print("Compiling GPU:", " ".join(cmd_g), flush=True)
    subprocess.check_call(cmd_g)
    cmd_c = ["g++", "-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off",
             "-shared", "-fPIC", "-DAV_USE_DOUBLE", str(wd / "eval_av2c_cpu.cpp"), "-o", str(wd / "libav2c_cpu.so")]
    print("Compiling CPU FP64:", " ".join(cmd_c), flush=True)
    subprocess.check_call(cmd_c)

def init_centers(seed_base):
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
        base = np.zeros(G_PAD, dtype=np.float64)
        base[0:56] = core
        base[56:60] = 2.0 * np.arctanh(W0 / 2.0).ravel()
        base[60:66] = np.arctanh(np.clip(rng.normal(0.0, 0.30, size=6), -0.85, 0.85))
        base[66:68] = [0.5, 0.5]
        base[68:76] = rng.normal(0.0, 0.35, size=8)
        for arm in range(4):
            centers[arm, rep] = base.copy()
    return centers

def eval_gpu(lib, dnas, arms, seeds, cap=12):
    n = len(arms)
    out = (AV2CResultF32 * n)()
    dc = np.ascontiguousarray(dnas, dtype=np.float32)
    ac = np.ascontiguousarray(arms, dtype=np.int32)
    sc = np.ascontiguousarray(seeds, dtype=np.uint64)
    lib.av2c_gpu_eval_batch(
        dc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ac.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_int(n), ctypes.c_int(cap), out
    )
    return out

def eval_cpu(lib, dnas, arms, seeds, cap=12, run_scale=0):
    n = len(arms)
    out = (AV2CResultF64 * n)()
    dc = np.ascontiguousarray(dnas, dtype=np.float32)
    ac = np.ascontiguousarray(arms, dtype=np.int32)
    sc = np.ascontiguousarray(seeds, dtype=np.uint64)
    lib.av2c_cpu_eval_batch(
        dc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ac.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_int(n), ctypes.c_int(cap), ctypes.c_int(run_scale), out
    )
    return out

def main():
    wd = Path(__file__).resolve().parent
    (wd / "raw").mkdir(exist_ok=True)
    (wd / "results").mkdir(exist_ok=True)
    (wd / "figures").mkdir(exist_ok=True)
    t0 = time.monotonic()

    compile_libs(wd)
    lib_g = ctypes.CDLL(str(wd / "libav2c_gpu.so"))
    lib_c = ctypes.CDLL(str(wd / "libav2c_cpu.so"))
    assert lib_g.av2c_sizeof_result() == ctypes.sizeof(AV2CResultF32)
    assert lib_c.av2c_cpu_sizeof_result() == ctypes.sizeof(AV2CResultF64)

    with open(wd / "initial.sha256", "w") as f:
        for fn in ["LOCK.initial.md", "av2c_core.hpp", "train_av2c_gpu.cu", "eval_av2c_cpu.cpp", "run_av2c_colab.py"]:
            if (wd / fn).exists():
                f.write(f"{sha256_file(wd / fn)}  {fn}\n")

    centers = init_centers(80000)
    pd = np.stack([centers[a, 0] for a in range(4)], axis=0).astype(np.float32)
    pa = np.arange(4, dtype=np.int32)
    ps = np.array([91234, 91235, 91236, 91237], dtype=np.uint64)
    rg = eval_gpu(lib_g, pd, pa, ps, 12)
    rc = eval_cpu(lib_c, pd, pa, ps, 12, 0)
    pdiff = max(abs(float(rg[i].fitness) - float(rc[i].fitness)) for i in range(4))
    print(f"[GATE] AV-2c GPU vs FP64 parity max diff: {pdiff:.3e}", flush=True)
    assert pdiff < 5e-3

    # Evolution: 100 gens x 4 arms x 2 reps x 256 pop x 2 worlds = 409,600 2-block continual+compositional lives
    N_GENS, N_PAIRS, N_WORLDS = 100, 128, 2
    N_POP = 2 * N_PAIRS
    total_lives = 4 * 2 * N_POP * N_WORLDS
    lib_g.av2c_gpu_init(ctypes.c_int(total_lives))

    m_ad = np.zeros_like(centers)
    v_ad = np.zeros_like(centers)
    lr = 0.08
    candidates = {a: [] for a in range(4)}
    b_sc = np.full((4, 2), -1e9)
    b_dna = np.zeros((4, 2, G_PAD), dtype=np.float32)
    b_gen = np.zeros((4, 2), dtype=np.int32)
    evo_rows = []
    rng_e = np.random.default_rng(81000)
    te0 = time.monotonic()

    for gen in range(1, N_GENS + 1):
        sigma = 0.35 + (0.08 - 0.35) * ((gen - 1) / (N_GENS - 1))
        eps_h = rng_e.normal(0.0, 1.0, size=(2, N_PAIRS, G_PAD))
        wseeds = np.array([30000 + gen * 16 + w for w in range(N_WORLDS)], dtype=np.uint64)
        bd = np.empty((total_lives, G_PAD), dtype=np.float32)
        ba = np.empty(total_lives, dtype=np.int32)
        bs = np.empty(total_lives, dtype=np.uint64)
        pop_d = np.empty((4, 2, N_POP, G_PAD), dtype=np.float32)
        idx = 0
        for arm in range(4):
            for rep in range(2):
                c = centers[arm, rep]
                pop = np.concatenate([c[None,:] + sigma * eps_h[rep], c[None,:] - sigma * eps_h[rep]], axis=0).astype(np.float32)
                pop_d[arm, rep] = pop
                for p in range(N_POP):
                    for w in range(N_WORLDS):
                        bd[idx] = pop[p]; ba[idx] = arm; bs[idx] = wseeds[w]; idx += 1
        tg0 = time.monotonic()
        res = eval_gpu(lib_g, bd, ba, bs, cap=12)
        dt = time.monotonic() - tg0
        fits = np.array([res[i].fitness for i in range(total_lives)], dtype=np.float64).reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)
        b1r  = np.array([res[i].seen_b1_retain for i in range(total_lives)], dtype=np.float64).reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)
        unc  = np.array([res[i].unseen_combo_match for i in range(total_lives)], dtype=np.float64).reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)
        atps = np.array([res[i].mean_atp for i in range(total_lives)], dtype=np.float64).reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)
        cols = np.array([res[i].active_cols for i in range(total_lives)], dtype=np.float64).reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)

        for arm in range(4):
            for rep in range(2):
                fp = fits[arm, rep]
                ord_i = np.argsort(fp)
                rnk = np.empty(N_POP)
                rnk[ord_i] = np.linspace(-0.5, 0.5, N_POP)
                grad = np.mean((rnk[:N_PAIRS] - rnk[N_PAIRS:])[:, None] * eps_h[rep], axis=0) / max(sigma, 1e-6)
                m_ad[arm, rep] = 0.9 * m_ad[arm, rep] + 0.1 * grad
                v_ad[arm, rep] = 0.999 * v_ad[arm, rep] + 0.001 * (grad * grad)
                centers[arm, rep] += lr * (m_ad[arm, rep] / (1 - 0.9**gen)) / (np.sqrt(v_ad[arm, rep] / (1 - 0.999**gen)) + 1e-8)
                bi = int(np.argmax(fp))
                if gen >= 51 and fp[bi] > b_sc[arm, rep]:
                    b_sc[arm, rep] = fp[bi]; b_dna[arm, rep] = pop_d[arm, rep, bi].copy(); b_gen[arm, rep] = gen
                if gen in (60, 80, 100):
                    candidates[arm].append((f"mean_g{gen}_r{rep}", rep, centers[arm, rep].astype(np.float32).copy()))
                evo_rows.append({
                    "gen": gen, "arm": ARM_NAMES[arm], "rep": rep, "mean_fit": float(fp.mean()),
                    "b1_retain": float(b1r[arm, rep].mean()), "unseen_combo": float(unc[arm, rep].mean()),
                    "mean_atp": float(atps[arm, rep].mean()), "active_cols": float(cols[arm, rep].mean()), "sec": dt
                })
        if gen % 10 == 0 or gen == 1:
            print(f"Gen {gen:3d}/{N_GENS} ({dt:.2f}s) | " + " | ".join(
                f"{['A','B','C','D'][a]}:fit={fits[a].mean():.2f}/b1={b1r[a].mean():.2f}/uc={unc[a].mean():.2f}/atp={atps[a].mean():.2f}/c={cols[a].mean():.1f}"
                for a in range(4)
            ), flush=True)

    evo_sec = time.monotonic() - te0
    for arm in range(4):
        for rep in range(2):
            candidates[arm].append((f"bestdraw_g{b_gen[arm, rep]}_r{rep}", rep, b_dna[arm, rep].copy()))
    with open(wd / "results" / "evolution.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(evo_rows[0].keys())); w.writeheader(); w.writerows(evo_rows)

    # Independent FP64 Selection (seeds 9617..9624)
    val_seeds = np.arange(9617, 9625, dtype=np.uint64)
    champions = {}
    sel_rows = []
    for arm in range(4):
        best_v, best_c = -1e9, None
        for lbl, rep, dna in candidates[arm]:
            res = eval_cpu(lib_c, np.repeat(dna[None,:], len(val_seeds), axis=0),
                           np.full(len(val_seeds), arm, dtype=np.int32), val_seeds, 12, 0)
            vf = float(np.mean([r.fitness for r in res]))
            sel_rows.append({"arm": ARM_NAMES[arm], "label": lbl, "rep": rep, "val_fit": vf,
                             "b1_retain": float(np.mean([r.seen_b1_retain for r in res])),
                             "unseen_combo": float(np.mean([r.unseen_combo_match for r in res])),
                             "mean_atp": float(np.mean([r.mean_atp for r in res]))})
            if vf > best_v:
                best_v, best_c = vf, (lbl, rep, dna.copy(), vf)
        champions[arm] = best_c
        np.savez(wd / "raw" / f"champion_arm{arm}.npz", dna=best_c[2], arm=arm, label=best_c[0])
        print(f"[SELECT FP64] {ARM_NAMES[arm]} -> {best_c[0]} val_fit={best_c[3]:.4f}", flush=True)

    with open(wd / "results" / "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sel_rows[0].keys())); w.writeheader(); w.writerows(sel_rows)

    with open(wd / "LOCK.md", "w") as f:
        f.write("# AV-2c 冻结冠军锁（解封盲种 9501..9532 前写入）\n\n")
        for arm in range(4):
            lbl, rep, dna, vf = champions[arm]
            f.write(f"- **{ARM_NAMES[arm]}** ({ARM_NET_BYTES[arm]} B): `{lbl}` (rep {rep}), val_fit={vf:.6f}, sha256=`{sha256_file(wd / 'raw' / f'champion_arm{arm}.npz')}`\n")
    with open(wd / "frozen.sha256", "w") as f:
        f.write(f"{sha256_file(wd / 'LOCK.md')}  LOCK.md\n")
        for arm in range(4):
            fn = f"raw/champion_arm{arm}.npz"
            f.write(f"{sha256_file(wd / fn)}  {fn}\n")

    # Math audit on all 4 champions (including cap=64 latency!)
    math_audit = {}
    for arm in range(4):
        dna = champions[arm][2]
        m = (ctypes.c_double * 4)()
        lib_c.av2c_cpu_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_int(arm), m)
        rg = eval_gpu(lib_g, dna[None,:], np.array([arm], dtype=np.int32), np.array([9617], dtype=np.uint64), 12)
        rc = eval_cpu(lib_c, dna[None,:], np.array([arm], dtype=np.int32), np.array([9617], dtype=np.uint64), 12, 0)
        gd = abs(float(rg[0].fitness) - float(rc[0].fitness))
        math_audit[ARM_NAMES[arm]] = {
            "net_bytes": ARM_NET_BYTES[arm], "perm_err_48": float(m[0]),
            "odd_err_100k": float(m[1]), "zero_drift_100k": float(m[2]),
            "p99_cap64_ms": float(m[3]), "gpu_vs_fp64_diff": gd
        }
        print(f"[AUDIT] {ARM_NAMES[arm]}: perm={m[0]:.2e} odd={m[1]:.1e} zero={m[2]:.1e} p99_64={m[3]:.5f}ms gdiff={gd:.2e}", flush=True)
        assert m[0] < 1e-12 and m[1] == 0.0 and m[2] == 0.0 and m[3] < 0.2

    # ===== Sealed 32-Seed Native FP64 Blind Exam (9501..9532): 2x2 + FULL CAP=8->16->32->64 SCALING LAW! =====
    blind_seeds = np.arange(9501, 9533, dtype=np.uint64)
    specs = [
        # Core 2x2 at cap=12 (no scaling suite to keep fast)
        ("A_NoATP_Iso",      0, champions[0][2], 12, 0),
        ("B_ATP_Iso",        1, champions[1][2], 12, 0),
        ("C_NoATP_Subspace", 2, champions[2][2], 12, 0),
        ("D_ATP_Subspace",   3, champions[3][2], 12, 0),
        # Continuous Scaling Up: cap = 8 -> 16 -> 32 -> 64 (EXACT SAME DNA!) on BOTH D (Subspace+ATP) & B (Iso+ATP)
        ("D_Scale_Cap8",     3, champions[3][2], 8,  1),
        ("D_Scale_Cap16",    3, champions[3][2], 16, 1),
        ("D_Scale_Cap32",    3, champions[3][2], 32, 1),
        ("D_Scale_Cap64",    3, champions[3][2], 64, 1),
        ("B_Scale_Cap8",     1, champions[1][2], 8,  1),
        ("B_Scale_Cap16",    1, champions[1][2], 16, 1),
        ("B_Scale_Cap32",    1, champions[1][2], 32, 1),
        ("B_Scale_Cap64",    1, champions[1][2], 64, 1),
    ]
    blind_rows, per_spec = [], {}
    for name, arm, dna, cap, rsc in specs:
        res = eval_cpu(lib_c, np.repeat(dna[None,:], len(blind_seeds), axis=0),
                       np.full(len(blind_seeds), arm, dtype=np.int32), blind_seeds, cap, rsc)
        rs = []
        for i, sd in enumerate(blind_seeds):
            r = res[i]
            row = {
                "arm": name, "seed": int(sd), "cap": cap,
                "fitness": float(r.fitness), "skill_raw": float(r.skill_raw),
                "seen_b1_retain": float(r.seen_b1_retain), "seen_b2_match": float(r.seen_b2_match),
                "unseen_combo": float(r.unseen_combo_match),
                "ood_amp": float(r.ood_amp), "ood_silence": float(r.ood_silence),
                "mean_atp": float(r.mean_atp), "atp_remodel": float(r.mean_atp_remodel),
                "active_cols": float(r.active_cols), "beta_aniso": float(r.beta_anisotropy),
                "life36_match": float(r.life36_mean_match),
                "life36_early12": float(r.life36_early12_retain),
                "life36_mastered": float(r.life36_mastered_cnt),
                "life36_cols": float(r.life36_active_cols),
                "grid6x6_seen": float(r.grid6x6_seen_match),
                "grid6x6_unseen": float(r.grid6x6_unseen_match),
                "trace_hash": int(r.trace_hash),
            }
            blind_rows.append(row); rs.append(row)
        per_spec[name] = rs
        if rsc == 0:
            print(
                f"[BLIND 2x2]   {name:17s} | B1_ret={np.mean([x['seen_b1_retain'] for x in rs]):.3f} "
                f"| B2={np.mean([x['seen_b2_match'] for x in rs]):.3f} "
                f"| UNSEEN_COMBO={np.mean([x['unseen_combo'] for x in rs]):.3f} "
                f"| OOD_sil={np.mean([x['ood_silence'] for x in rs])*100:5.1f}% "
                f"| ATP={np.mean([x['mean_atp'] for x in rs]):.3f} (rem={np.mean([x['atp_remodel'] for x in rs]):.3f}) "
                f"| cols={np.mean([x['active_cols'] for x in rs]):.1f} | aniso={np.mean([x['beta_aniso'] for x in rs]):.3f}",
                flush=True
            )
        else:
            print(
                f"[BLIND SCALE] {name:17s} | Life36={np.mean([x['life36_match'] for x in rs]):.3f} "
                f"(early12={np.mean([x['life36_early12'] for x in rs]):.3f}, mast={np.mean([x['life36_mastered'] for x in rs]):.1f}/36, cols={np.mean([x['life36_cols'] for x in rs]):.1f}) "
                f"| 6x6_seen={np.mean([x['grid6x6_seen'] for x in rs]):.3f} | 6x6_UNSEEN={np.mean([x['grid6x6_unseen'] for x in rs]):.3f}",
                flush=True
            )

    with open(wd / "results" / "blind_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(blind_rows[0].keys())); w.writeheader(); w.writerows(blind_rows)

    def vec(nm, k): return np.array([r[k] for r in per_spec[nm]], dtype=np.float64)
    tests = [
        ("Subspace_Main", "unseen_combo", 0.5*(vec("C_NoATP_Subspace","unseen_combo")+vec("D_ATP_Subspace","unseen_combo")) - 0.5*(vec("A_NoATP_Iso","unseen_combo")+vec("B_ATP_Iso","unseen_combo"))),
        ("Subspace_Main", "beta_aniso",   0.5*(vec("C_NoATP_Subspace","beta_aniso")+vec("D_ATP_Subspace","beta_aniso")) - 0.5*(vec("A_NoATP_Iso","beta_aniso")+vec("B_ATP_Iso","beta_aniso"))),
        ("ATP_Main",      "mean_atp",     0.5*(vec("B_ATP_Iso","mean_atp")+vec("D_ATP_Subspace","mean_atp")) - 0.5*(vec("A_NoATP_Iso","mean_atp")+vec("C_NoATP_Subspace","mean_atp"))),
        ("ATP_Main",      "atp_remodel",  0.5*(vec("B_ATP_Iso","atp_remodel")+vec("D_ATP_Subspace","atp_remodel")) - 0.5*(vec("A_NoATP_Iso","atp_remodel")+vec("C_NoATP_Subspace","atp_remodel"))),
        ("ATP_Main",      "unseen_combo", 0.5*(vec("B_ATP_Iso","unseen_combo")+vec("D_ATP_Subspace","unseen_combo")) - 0.5*(vec("A_NoATP_Iso","unseen_combo")+vec("C_NoATP_Subspace","unseen_combo"))),
        ("D_vs_B",        "unseen_combo", vec("D_ATP_Subspace","unseen_combo") - vec("B_ATP_Iso","unseen_combo")),
        ("D_vs_A",        "unseen_combo", vec("D_ATP_Subspace","unseen_combo") - vec("A_NoATP_Iso","unseen_combo")),
        ("D_vs_A",        "mean_atp",     vec("D_ATP_Subspace","mean_atp") - vec("A_NoATP_Iso","mean_atp")),
        ("D_vs_C",        "mean_atp",     vec("D_ATP_Subspace","mean_atp") - vec("C_NoATP_Subspace","mean_atp")),
        ("D_vs_B",        "seen_b1_retain", vec("D_ATP_Subspace","seen_b1_retain") - vec("B_ATP_Iso","seen_b1_retain")),
        ("D_64_vs_8",     "life36_mastered", vec("D_Scale_Cap64","life36_mastered") - vec("D_Scale_Cap8","life36_mastered")),
        ("D_64_vs_16",    "life36_mastered", vec("D_Scale_Cap64","life36_mastered") - vec("D_Scale_Cap16","life36_mastered")),
        ("D_64_vs_32",    "life36_mastered", vec("D_Scale_Cap64","life36_mastered") - vec("D_Scale_Cap32","life36_mastered")),
        ("D_32_vs_16",    "life36_mastered", vec("D_Scale_Cap32","life36_mastered") - vec("D_Scale_Cap16","life36_mastered")),
        ("D_64_vs_8",     "life36_early12",  vec("D_Scale_Cap64","life36_early12") - vec("D_Scale_Cap8","life36_early12")),
        ("D_64_vs_16",    "life36_early12",  vec("D_Scale_Cap64","life36_early12") - vec("D_Scale_Cap16","life36_early12")),
        ("D_64_vs_8",     "grid6x6_unseen",  vec("D_Scale_Cap64","grid6x6_unseen") - vec("D_Scale_Cap8","grid6x6_unseen")),
        ("D64_vs_B64",    "grid6x6_unseen",  vec("D_Scale_Cap64","grid6x6_unseen") - vec("B_Scale_Cap64","grid6x6_unseen")),
        ("D64_vs_B64",    "life36_mastered", vec("D_Scale_Cap64","life36_mastered") - vec("B_Scale_Cap64","life36_mastered")),
        ("B_64_vs_8",     "life36_mastered", vec("B_Scale_Cap64","life36_mastered") - vec("B_Scale_Cap8","life36_mastered")),
        ("B_64_vs_16",    "life36_mastered", vec("B_Scale_Cap64","life36_mastered") - vec("B_Scale_Cap16","life36_mastered")),
        ("B_64_vs_32",    "life36_mastered", vec("B_Scale_Cap64","life36_mastered") - vec("B_Scale_Cap32","life36_mastered")),
    ]
    hrows, rps = [], []
    for cn, mk, diff in tests:
        p, nz = exact_paired_wilcoxon(diff, np.zeros_like(diff))
        rps.append(p)
        hrows.append({"contrast": cn, "metric": mk, "mean_diff": float(np.mean(diff)),
                      "median_diff": float(np.median(diff)), "n_nonzero": int(nz), "p_raw": p})
    pa = holm_adjust(rps)
    for i, r in enumerate(hrows):
        r["p_holm"] = float(pa[i]); r["sig_005"] = bool(pa[i] < 0.05)
    with open(wd / "results" / "paired_holm.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hrows[0].keys())); w.writeheader(); w.writerows(hrows)

    summary = {
        "evo_lives": int(N_GENS * total_lives), "evo_seconds": evo_sec,
        "total_seconds": time.monotonic() - t0,
        "champions": {ARM_NAMES[a]: {"label": champions[a][0], "rep": int(champions[a][1]), "val_fit": float(champions[a][3]), "net_bytes": ARM_NET_BYTES[a]} for a in range(4)},
        "blind_summary": {
            nm: {k: float(np.mean([x[k] for x in rs])) for k in rs[0].keys() if k not in ("arm", "seed", "trace_hash")}
            for nm, rs in per_spec.items()
        },
        "holm_total": len(hrows), "holm_significant": sum(1 for r in hrows if r["sig_005"]),
    }
    with open(wd / "results" / "summary.json", "w") as f: json.dump(summary, f, indent=2)
    with open(wd / "results" / "audit.json", "w") as f: json.dump({"engineering": "PASS", "math": math_audit}, f, indent=2)
    print(f"[DONE] AV-2c complete in {summary['total_seconds']:.1f}s | Holm sig: {summary['holm_significant']}/{summary['holm_total']}", flush=True)

if __name__ == "__main__":
    main()
