import ctypes
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path
import numpy as np

G_PAD = 80
ARM_NAMES = ["A_NoSoc_NoDream", "B_NoSoc_Dream", "C_Soc_NoDream", "D_Soc_Dream"]
ARM_NET_BYTES = [304, 308, 308, 312]

def make_res_struct(ct):
    class AV2Result(ctypes.Structure):
        _fields_ = [
            ("fitness", ct),
            ("imit_before_dream", ct),
            ("imit_after_dream", ct),
            ("dream_gain", ct),
            ("social_match", ct),
            ("gaze_acuity", ct),
            ("unseen_amp", ct),
            ("unseen_silence_rate", ct),
            ("auroc_unseen", ct),
            ("auroc_uncert", ct),
            ("active_cols_p3", ct),
            ("scale20_mean_match", ct),
            ("scale20_mastered_cnt", ct),
            ("scale20_active_cols", ct),
            ("dialogue_acc", ct),
            ("dialogue_cos", ct),
            ("trace_hash", ctypes.c_uint64),
        ]
    return AV2Result

AV2ResultF32 = make_res_struct(ctypes.c_float)
AV2ResultF64 = make_res_struct(ctypes.c_double)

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
             *([arch_flag] if arch_flag else []), str(wd / "train_av2_gpu.cu"), "-o", str(wd / "libav2_gpu.so")]
    print("Compiling GPU:", " ".join(cmd_g), flush=True)
    subprocess.check_call(cmd_g)
    cmd_c = ["g++", "-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off",
             "-shared", "-fPIC", "-DAV_USE_DOUBLE", str(wd / "eval_av2_cpu.cpp"), "-o", str(wd / "libav2_cpu.so")]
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
        base[68:78] = rng.normal(0.0, 0.35, size=10)
        for arm in range(4):
            centers[arm, rep] = base.copy()
    return centers

def eval_gpu(lib, dnas, arms, seeds, fb=0, cap=16):
    n = len(arms)
    out = (AV2ResultF32 * n)()
    dc = np.ascontiguousarray(dnas, dtype=np.float32)
    ac = np.ascontiguousarray(arms, dtype=np.int32)
    sc = np.ascontiguousarray(seeds, dtype=np.uint64)
    lib.av2_gpu_eval_batch(
        dc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ac.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_int(n), ctypes.c_int(fb), ctypes.c_int(cap), out
    )
    return out

def eval_cpu(lib, dnas, arms, seeds, fb=0, cap=16, frz=0, fgaze=0, sc20=0, dlg=0, mdlg=0):
    n = len(arms)
    out = (AV2ResultF64 * n)()
    dc = np.ascontiguousarray(dnas, dtype=np.float32)
    ac = np.ascontiguousarray(arms, dtype=np.int32)
    sc = np.ascontiguousarray(seeds, dtype=np.uint64)
    lib.av2_cpu_eval_batch(
        dc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ac.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_int(n), ctypes.c_int(fb), ctypes.c_int(cap),
        ctypes.c_int(frz), ctypes.c_int(fgaze), ctypes.c_int(sc20),
        ctypes.c_int(dlg), ctypes.c_int(mdlg), out
    )
    return out

def main():
    wd = Path(__file__).resolve().parent
    (wd / "raw").mkdir(exist_ok=True)
    (wd / "results").mkdir(exist_ok=True)
    (wd / "figures").mkdir(exist_ok=True)

    t0 = time.monotonic()
    compile_libs(wd)
    lib_g = ctypes.CDLL(str(wd / "libav2_gpu.so"))
    lib_c = ctypes.CDLL(str(wd / "libav2_cpu.so"))
    assert lib_g.av2_sizeof_result() == ctypes.sizeof(AV2ResultF32)
    assert lib_c.av2_cpu_sizeof_result() == ctypes.sizeof(AV2ResultF64)

    with open(wd / "initial.sha256", "w") as f:
        for fn in ["LOCK.initial.md", "av2_core.hpp", "train_av2_gpu.cu", "eval_av2_cpu.cpp", "run_av2_colab.py"]:
            if (wd / fn).exists():
                f.write(f"{sha256_file(wd / fn)}  {fn}\n")

    centers = init_centers(70000)
    # Pre-flight GPU vs FP64 parity
    pd = np.stack([centers[a, 0] for a in range(4)], axis=0).astype(np.float32)
    pa = np.arange(4, dtype=np.int32)
    ps = np.array([81234, 81235, 81236, 81237], dtype=np.uint64)
    rg = eval_gpu(lib_g, pd, pa, ps, 0, 16)
    rc = eval_cpu(lib_c, pd, pa, ps, 0, 16)
    pdiff = max(abs(float(rg[i].fitness) - float(rc[i].fitness)) for i in range(4))
    print(f"[GATE] AV-2 GPU vs FP64 parity max diff: {pdiff:.3e}", flush=True)
    assert pdiff < 5e-3

    # Evolution: 100 gens x 4 arms x 2 reps x 256 pop x 4 worlds = 819,200 lives
    N_GENS, N_PAIRS, N_WORLDS = 100, 128, 4
    N_POP = 2 * N_PAIRS
    total_lives = 4 * 2 * N_POP * N_WORLDS
    lib_g.av2_gpu_init(ctypes.c_int(total_lives))

    m_ad = np.zeros_like(centers)
    v_ad = np.zeros_like(centers)
    lr = 0.08
    candidates = {a: [] for a in range(4)}
    b_sc = np.full((4, 2), -1e9)
    b_dna = np.zeros((4, 2, G_PAD), dtype=np.float32)
    b_gen = np.zeros((4, 2), dtype=np.int32)
    evo_rows = []
    rng_e = np.random.default_rng(71000)
    te0 = time.monotonic()

    for gen in range(1, N_GENS + 1):
        sigma = 0.35 + (0.08 - 0.35) * ((gen - 1) / (N_GENS - 1))
        eps_h = rng_e.normal(0.0, 1.0, size=(2, N_PAIRS, G_PAD))
        wseeds = np.array([20000 + gen * 16 + w for w in range(N_WORLDS)], dtype=np.uint64)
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
        res = eval_gpu(lib_g, bd, ba, bs, 0, 16)
        dt = time.monotonic() - tg0
        fits = np.array([res[i].fitness for i in range(total_lives)], dtype=np.float64).reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)
        im_a = np.array([res[i].imit_after_dream for i in range(total_lives)], dtype=np.float64).reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)
        dg   = np.array([res[i].dream_gain for i in range(total_lives)], dtype=np.float64).reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)
        sm   = np.array([res[i].social_match for i in range(total_lives)], dtype=np.float64).reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)
        ga   = np.array([res[i].gaze_acuity for i in range(total_lives)], dtype=np.float64).reshape(4, 2, N_POP, N_WORLDS).mean(axis=3)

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
                    "best_fit": float(fp[bi]), "imit_after": float(im_a[arm, rep].mean()),
                    "dream_gain": float(dg[arm, rep].mean()), "social_match": float(sm[arm, rep].mean()),
                    "gaze_acuity": float(ga[arm, rep].mean()), "sec": dt
                })
        if gen % 10 == 0 or gen == 1:
            print(f"Gen {gen:3d}/{N_GENS} ({dt:.2f}s) | " + " | ".join(
                f"{['A','B','C','D'][a]}:fit={fits[a].mean():.2f}/im={im_a[a].mean():.2f}/dg={dg[a].mean():+.2f}/soc={sm[a].mean():.2f}/gz={ga[a].mean():.2f}"
                for a in range(4)
            ), flush=True)

    evo_sec = time.monotonic() - te0
    for arm in range(4):
        for rep in range(2):
            candidates[arm].append((f"bestdraw_g{b_gen[arm, rep]}_r{rep}", rep, b_dna[arm, rep].copy()))

    with open(wd / "results" / "evolution.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(evo_rows[0].keys())); w.writeheader(); w.writerows(evo_rows)

    # Independent Native FP64 Selection (seeds 9217..9224)
    val_seeds = np.arange(9217, 9225, dtype=np.uint64)
    champions = {}
    sel_rows = []
    for arm in range(4):
        best_v, best_c = -1e9, None
        for lbl, rep, dna in candidates[arm]:
            res = eval_cpu(lib_c, np.repeat(dna[None,:], len(val_seeds), axis=0),
                           np.full(len(val_seeds), arm, dtype=np.int32), val_seeds, 0, 16)
            vf = float(np.mean([r.fitness for r in res]))
            sel_rows.append({"arm": ARM_NAMES[arm], "label": lbl, "rep": rep, "val_fit": vf,
                             "imit_after": float(np.mean([r.imit_after_dream for r in res])),
                             "dream_gain": float(np.mean([r.dream_gain for r in res])),
                             "social_match": float(np.mean([r.social_match for r in res]))})
            if vf > best_v:
                best_v, best_c = vf, (lbl, rep, dna.copy(), vf)
        champions[arm] = best_c
        np.savez(wd / "raw" / f"champion_arm{arm}.npz", dna=best_c[2], arm=arm, label=best_c[0])
        print(f"[SELECT FP64] {ARM_NAMES[arm]} -> {best_c[0]} val_fit={best_c[3]:.4f}", flush=True)

    with open(wd / "results" / "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sel_rows[0].keys())); w.writeheader(); w.writerows(sel_rows)

    with open(wd / "LOCK.md", "w") as f:
        f.write("# AV-2 冻结冠军锁（解封盲种 9101..9132 前写入）\n\n")
        for arm in range(4):
            lbl, rep, dna, vf = champions[arm]
            h = sha256_file(wd / "raw" / f"champion_arm{arm}.npz")
            f.write(f"- **{ARM_NAMES[arm]}** ({ARM_NET_BYTES[arm]} B): `{lbl}` (rep {rep}), val_fit={vf:.6f}, sha256=`{h}`\n")
    with open(wd / "frozen.sha256", "w") as f:
        f.write(f"{sha256_file(wd / 'LOCK.md')}  LOCK.md\n")
        for arm in range(4):
            fn = f"raw/champion_arm{arm}.npz"
            f.write(f"{sha256_file(wd / fn)}  {fn}\n")

    # Math audit on all 4 champions
    math_audit = {}
    for arm in range(4):
        dna = champions[arm][2]
        m = (ctypes.c_double * 5)()
        lib_c.av2_cpu_math_audit(dna.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_int(arm), m)
        rg = eval_gpu(lib_g, dna[None,:], np.array([arm], dtype=np.int32), np.array([9217], dtype=np.uint64), 0, 16)
        rc = eval_cpu(lib_c, dna[None,:], np.array([arm], dtype=np.int32), np.array([9217], dtype=np.uint64), 0, 16)
        gd = abs(float(rg[0].fitness) - float(rc[0].fitness))
        math_audit[ARM_NAMES[arm]] = {
            "net_bytes": ARM_NET_BYTES[arm], "perm_err_48": float(m[0]),
            "odd_err_100k": float(m[1]), "zero_drift_100k": float(m[2]),
            "dream_overt_u": float(m[3]), "p99_ms": float(m[4]), "gpu_vs_fp64_diff": gd
        }
        print(f"[AUDIT] {ARM_NAMES[arm]}: perm={m[0]:.2e} odd={m[1]:.1e} zero={m[2]:.1e} dream_u={m[3]:.1e} p99={m[4]:.5f}ms gdiff={gd:.2e}", flush=True)
        assert m[0] < 1e-12 and m[1] == 0.0 and m[2] == 0.0 and m[3] == 0.0 and m[4] < 0.2

    # Sealed 32-seed Native FP64 Blind Exam (9101..9132)
    blind_seeds = np.arange(9101, 9133, dtype=np.uint64)
    specs = [
        # (name, arm, dna, cap, frz, fgaze, sc20, dlg, mdlg)
        ("A_NoSoc_NoDream", 0, champions[0][2], 16, 0, 0, 0, 0, 0),
        ("B_NoSoc_Dream",   1, champions[1][2], 16, 0, 0, 0, 0, 0),
        ("C_Soc_NoDream",   2, champions[2][2], 16, 0, 0, 0, 0, 0),
        ("D_Soc_Dream",     3, champions[3][2], 16, 0, 0, 1, 1, 0),
        ("D_NoPlastic",     3, champions[3][2], 16, 1, 0, 0, 0, 0),
        ("D_NoGaze",        3, champions[3][2], 16, 0, 1, 0, 0, 0),
        ("D_Cap8_Scale20",  3, champions[3][2], 8,  0, 0, 1, 0, 0),
        ("D_Cap32_Scale20", 3, champions[3][2], 32, 0, 0, 1, 0, 0),
        ("D_MutedDialogue", 3, champions[3][2], 16, 0, 0, 0, 1, 1),
    ]
    blind_rows = []
    per_spec = {}
    for name, arm, dna, cap, frz, fg, sc20, dlg, mdlg in specs:
        res = eval_cpu(lib_c, np.repeat(dna[None,:], len(blind_seeds), axis=0),
                       np.full(len(blind_seeds), arm, dtype=np.int32), blind_seeds,
                       fb=1, cap=cap, frz=frz, fgaze=fg, sc20=sc20, dlg=dlg, mdlg=mdlg)
        rs = []
        for i, sd in enumerate(blind_seeds):
            r = res[i]
            row = {
                "arm": name, "seed": int(sd), "fitness": float(r.fitness),
                "imit_before": float(r.imit_before_dream), "imit_after": float(r.imit_after_dream),
                "dream_gain": float(r.dream_gain), "social_match": float(r.social_match),
                "gaze_acuity": float(r.gaze_acuity), "unseen_amp": float(r.unseen_amp),
                "unseen_silence": float(r.unseen_silence_rate),
                "auroc_unseen": float(r.auroc_unseen), "auroc_uncert": float(r.auroc_uncert),
                "active_cols_p3": float(r.active_cols_p3),
                "scale20_match": float(r.scale20_mean_match),
                "scale20_mastered": float(r.scale20_mastered_cnt),
                "scale20_cols": float(r.scale20_active_cols),
                "dialogue_acc": float(r.dialogue_acc), "dialogue_cos": float(r.dialogue_cos),
                "trace_hash": int(r.trace_hash),
            }
            blind_rows.append(row); rs.append(row)
        per_spec[name] = rs
        print(
            f"[BLIND] {name:16s} | im={np.mean([x['imit_before'] for x in rs]):.3f}->{np.mean([x['imit_after'] for x in rs]):.3f} "
            f"(dg={np.mean([x['dream_gain'] for x in rs]):+.3f}) | soc={np.mean([x['social_match'] for x in rs]):.3f} "
            f"| gz={np.mean([x['gaze_acuity'] for x in rs]):.3f} | u_sil={np.mean([x['unseen_silence'] for x in rs])*100:5.1f}% "
            f"| AUROC={np.mean([x['auroc_unseen'] for x in rs]):.2f}/{np.mean([x['auroc_uncert'] for x in rs]):.2f} "
            f"| sc20={np.mean([x['scale20_match'] for x in rs]):.3f}({np.mean([x['scale20_mastered'] for x in rs]):.1f}/20,c={np.mean([x['scale20_cols'] for x in rs]):.1f}) "
            f"| dlg={np.mean([x['dialogue_acc'] for x in rs])*100:5.1f}%({np.mean([x['dialogue_cos'] for x in rs]):.2f})",
            flush=True
        )

    with open(wd / "results" / "blind_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(blind_rows[0].keys())); w.writeheader(); w.writerows(blind_rows)

    # Global Holm family
    def vec(nm, k): return np.array([r[k] for r in per_spec[nm]], dtype=np.float64)
    tests = [
        ("Social_Main", "social_match", 0.5*(vec("C_Soc_NoDream","social_match")+vec("D_Soc_Dream","social_match")) - 0.5*(vec("A_NoSoc_NoDream","social_match")+vec("B_NoSoc_Dream","social_match"))),
        ("Dream_Main",  "dream_gain",   0.5*(vec("B_NoSoc_Dream","dream_gain")+vec("D_Soc_Dream","dream_gain")) - 0.5*(vec("A_NoSoc_NoDream","dream_gain")+vec("C_Soc_NoDream","dream_gain"))),
        ("Dream_Main",  "imit_after",   0.5*(vec("B_NoSoc_Dream","imit_after")+vec("D_Soc_Dream","imit_after")) - 0.5*(vec("A_NoSoc_NoDream","imit_after")+vec("C_Soc_NoDream","imit_after"))),
        ("D_vs_A",      "fitness",      vec("D_Soc_Dream","fitness") - vec("A_NoSoc_NoDream","fitness")),
        ("D_vs_A",      "social_match", vec("D_Soc_Dream","social_match") - vec("A_NoSoc_NoDream","social_match")),
        ("D_vs_A",      "dream_gain",   vec("D_Soc_Dream","dream_gain") - vec("A_NoSoc_NoDream","dream_gain")),
        ("D_vs_A",      "imit_after",   vec("D_Soc_Dream","imit_after") - vec("A_NoSoc_NoDream","imit_after")),
        ("D_vs_C",      "dream_gain",   vec("D_Soc_Dream","dream_gain") - vec("C_Soc_NoDream","dream_gain")),
        ("D_vs_C",      "imit_after",   vec("D_Soc_Dream","imit_after") - vec("C_Soc_NoDream","imit_after")),
        ("D_vs_B",      "social_match", vec("D_Soc_Dream","social_match") - vec("B_NoSoc_Dream","social_match")),
        ("D_vs_NoGaze", "gaze_acuity",  vec("D_Soc_Dream","gaze_acuity") - vec("D_NoGaze","gaze_acuity")),
        ("D_vs_NoGaze", "imit_after",   vec("D_Soc_Dream","imit_after") - vec("D_NoGaze","imit_after")),
        ("D_vs_NoGaze", "social_match", vec("D_Soc_Dream","social_match") - vec("D_NoGaze","social_match")),
        ("D_vs_NoPlast","imit_after",   vec("D_Soc_Dream","imit_after") - vec("D_NoPlastic","imit_after")),
        ("D_vs_NoPlast","social_match", vec("D_Soc_Dream","social_match") - vec("D_NoPlastic","social_match")),
        ("Cap32_vs_16", "scale20_match",vec("D_Cap32_Scale20","scale20_match") - vec("D_Soc_Dream","scale20_match")),
        ("Cap32_vs_16", "scale20_mastered", vec("D_Cap32_Scale20","scale20_mastered") - vec("D_Soc_Dream","scale20_mastered")),
        ("Cap32_vs_8",  "scale20_match",vec("D_Cap32_Scale20","scale20_match") - vec("D_Cap8_Scale20","scale20_match")),
        ("Cap32_vs_8",  "scale20_mastered", vec("D_Cap32_Scale20","scale20_mastered") - vec("D_Cap8_Scale20","scale20_mastered")),
        ("Cap16_vs_8",  "scale20_match",vec("D_Soc_Dream","scale20_match") - vec("D_Cap8_Scale20","scale20_match")),
        ("Dlg_vs_Mute", "dialogue_acc", vec("D_Soc_Dream","dialogue_acc") - vec("D_MutedDialogue","dialogue_acc")),
        ("Dlg_vs_Mute", "dialogue_cos", vec("D_Soc_Dream","dialogue_cos") - vec("D_MutedDialogue","dialogue_cos")),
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
    print(f"[DONE] AV-2 complete in {summary['total_seconds']:.1f}s | Holm sig: {summary['holm_significant']}/{summary['holm_total']}", flush=True)

if __name__ == "__main__":
    main()
