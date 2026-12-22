#!/usr/bin/env python3
"""Saturated-G4 Blackwell CUDA runner for Omni-9 (ALL 9 arm x rep lines = 5,760 lives/launch!).
Uses bit-exact Retina24 patch caching + 188-SM concurrent batching (~15 min for 748,800 lives!)."""
import ctypes, csv, json, math, os, subprocess, tarfile, time
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("OMNI9_ROOT", "/root/autodl-tmp/omni9"))
RAW = ROOT / "raw"
RES = ROOT / "results"
for d in (RAW, RES):
    d.mkdir(parents=True, exist_ok=True)

G_PAD = 140
ARMS = [
    ("A_OpenLoop_Omni8",            0, 132),  # 528 B
    ("B_ClosedLoop_NoInnerVoice",   1, 131),  # 524 B
    ("C_Omni9_InnerCritic_Growth",  2, 134),  # 536 B
]


def u01(x: float) -> float:
    return 0.5 + 0.5 * math.tanh(2.0 * math.tanh(0.5 * float(x)))


def decode_w(vec, sc=8.0) -> list:
    return [float(sc * math.tanh(0.5 * float(x))) for x in vec]


def decode_slow_ts(dna: np.ndarray, arm_id: int) -> dict:
    sa = 0.0008 + 0.020 * u01(dna[118])
    st = 0.970 + 0.029 * u01(dna[119])
    d = {
        "slow_alpha": sa, "tau_wm_s": 0.02 / max(sa, 1e-6),
        "slow_trace": st, "tau_stc_s": 0.02 / max(1.0 - st, 1e-6),
        "slow_mod_w": float(6.0 * math.tanh(0.5 * float(dna[127]))),
    }
    if arm_id == 0:
        d["w_loop_slow"] = decode_w(dna[130:132], 10.0)
    elif arm_id == 2:
        d["w_loop_ctx"]  = float(10.0 * math.tanh(0.5 * float(dna[132])))
        d["w_loop_eval"] = float(10.0 * math.tanh(0.5 * float(dna[133])))
    return d


def build_gpu_lib():
    so_path = ROOT / "libomni9_gpu_fast.so"
    cc = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    ).decode().strip().splitlines()[0].strip().replace(".", "")
    arch = f"sm_{cc}"
    print(f"[G4-O9-SAT] Detected CUDA compute arch: {arch}", flush=True)
    subprocess.run([
        "nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
        str(ROOT / "train_omni9_gpu.cu"), "-o", str(so_path)
    ], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.omni9_gpu_eval_multi.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.omni9_gpu_eval_multi.restype = ctypes.c_int
    return lib


def eval_multi(lib, dnas_flat: np.ndarray, seeds_flat: np.ndarray, arms_flat: np.ndarray, cap_override: int = 32) -> np.ndarray:
    d_c = np.ascontiguousarray(dnas_flat, dtype=np.float32)
    s_c = np.ascontiguousarray(seeds_flat, dtype=np.uint64)
    a_c = np.ascontiguousarray(arms_flat, dtype=np.int32)
    total = d_c.shape[0]
    out = np.zeros((total, 22), dtype=np.float32)
    rc = lib.omni9_gpu_eval_multi(
        d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        a_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        total, cap_override,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"omni9_gpu_eval_multi failed rc={rc}")
    return out


def main():
    t0 = time.perf_counter()
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    ).decode().strip()
    print(f"[G4-O9-SAT] Compiling saturated Omni-9 CUDA kernel on {gpu_name} ...", flush=True)
    lib = build_gpu_lib()
    print(f"[G4-O9-SAT] Compiled in {time.perf_counter() - t0:.1f}s!", flush=True)

    N_REPS = 3
    N_GENS = 130
    AWAKEN_GEN = 45
    POP = 160
    HALF = POP // 2
    N_TR_SEEDS = 4
    VAL_SEEDS = np.arange(11031, 11047, dtype=np.uint64)

    runners = []
    for arm_name, arm_id, n_dim in ARMS:
        for rep in range(N_REPS):
            mu = np.zeros(G_PAD, dtype=np.float32)
            sigma = np.zeros(G_PAD, dtype=np.float32)
            sigma[:n_dim] = 0.35
            runners.append({
                "arm_name": arm_name, "arm_id": arm_id, "n_dim": n_dim, "rep": rep,
                "rng": np.random.default_rng(20269900 + arm_id * 100 + rep),
                "mu": mu, "sigma": sigma, "vel": np.zeros(G_PAD, dtype=np.float32),
                "best_mu": mu.copy(), "best_fit": -1e9,
            })

    arm_cands = {arm_name: [] for arm_name, _, _ in ARMS}
    evo_rows, sel_rows = [], []

    t_evo0 = time.perf_counter()
    for gen in range(1, N_GENS + 1):
        dnas_list, seeds_list, arms_list, pops_cache = [], [], [], []
        for r in runners:
            n_dim, arm_id, rep = r["n_dim"], r["arm_id"], r["rep"]
            if gen == AWAKEN_GEN + 1 and arm_id in (0, 2):
                lo, hi = (115, n_dim)
                r["mu"][lo:hi] = 0.0
                r["vel"][lo:hi] = 0.0
                r["sigma"][lo:hi] = 0.65
                r["best_fit"] = -1e9
            z = r["rng"].standard_normal((HALF, G_PAD), dtype=np.float32)
            z[:, n_dim:] = 0.0
            dp = z * r["sigma"][None, :]
            pop = np.vstack([r["mu"][None, :] + dp, r["mu"][None, :] - dp]).astype(np.float32)
            pop[:, n_dim:] = 0.0
            pops_cache.append((z, dp, pop))

            seeds = np.arange(990000 + gen * 100 + rep * 10,
                              990000 + gen * 100 + rep * 10 + N_TR_SEEDS, dtype=np.uint64)
            dnas_list.append(np.repeat(pop, N_TR_SEEDS, axis=0))
            seeds_list.append(np.tile(seeds, POP))
            arms_list.append(np.full(POP * N_TR_SEEDS, arm_id, dtype=np.int32))

        all_out = eval_multi(lib, np.vstack(dnas_list), np.concatenate(seeds_list), np.concatenate(arms_list), 32)
        all_out = all_out.reshape(len(runners), POP, N_TR_SEEDS, 22)

        for ri, r in enumerate(runners):
            z, dp, pop = pops_cache[ri]
            out = all_out[ri]
            n_dim, arm_id, rep, arm_name = r["n_dim"], r["arm_id"], r["rep"], r["arm_name"]
            fits = out[:, :, 0].mean(axis=1)

            order = np.argsort(fits)
            ranks = np.empty(POP, dtype=np.float32)
            ranks[order] = np.linspace(-0.5, 0.5, POP, dtype=np.float32)
            r_pos, r_neg = ranks[:HALF], ranks[HALF:]

            g_mu = (0.5 * (r_pos - r_neg)[:, None] * dp).mean(axis=0)
            g_mu[n_dim:] = 0.0
            max_speed = 0.30 if gen <= AWAKEN_GEN else (0.24 if gen <= 95 else 0.11)
            step_sz = max_speed * 0.50
            g_norm = float(np.linalg.norm(g_mu[:n_dim]))
            if g_norm > 1e-8:
                r["vel"][:n_dim] = 0.90 * r["vel"][:n_dim] + step_sz * (g_mu[:n_dim] / g_norm)
                v_norm = float(np.linalg.norm(r["vel"][:n_dim]))
                if v_norm > max_speed:
                    r["vel"][:n_dim] *= (max_speed / v_norm)
                r["mu"][:n_dim] = np.clip(r["mu"][:n_dim] + r["vel"][:n_dim], -4.5, 4.5)
            r["mu"][n_dim:] = 0.0

            r_pair_mean = 0.5 * (r_pos + r_neg)
            g_sig = (r_pair_mean[:, None] * (z * z - 1.0)).mean(axis=0)
            g_sig[n_dim:] = 0.0
            mult = np.clip(1.0 + 1.2 * g_sig, 0.92, 1.08).astype(np.float32)
            r["sigma"][:n_dim] = np.clip(r["sigma"][:n_dim] * mult[:n_dim], 0.025, 0.65)
            if arm_id in (0, 2) and AWAKEN_GEN < gen <= 100:
                r["sigma"][115:n_dim] = np.maximum(r["sigma"][115:n_dim], 0.12)
            r["sigma"][n_dim:] = 0.0

            b_idx = int(np.argmax(fits))
            if fits[b_idx] > r["best_fit"]:
                r["best_fit"] = float(fits[b_idx])
                r["best_mu"] = pop[b_idx].copy()

            mean_m = out.mean(axis=(0, 1))
            top_m = out[b_idx].mean(axis=0)
            evo_rows.append([
                arm_name, rep, gen, float(mean_m[0]), float(top_m[0]),
                float(top_m[1]), float(top_m[2]), float(top_m[3]),
                float(top_m[6]), float(top_m[7]), float(top_m[8]), float(top_m[9]),
                float(top_m[10]), float(top_m[11]), float(top_m[12]),
                float(top_m[13]), float(top_m[14]), float(top_m[15]),
                float(top_m[16]), float(top_m[17]), float(top_m[18]),
            ])
            if gen in (100, 115, 130):
                arm_cands[arm_name].append((f"mean_g{gen}_r{rep}", rep, r["mu"].copy()))
            if gen == N_GENS:
                arm_cands[arm_name].append((f"best_r{rep}", rep, r["best_mu"].copy()))

        if gen in (1, 15, 30, 45, 65, 85, 105, 120, 130):
            dt = time.perf_counter() - t_evo0
            print(f"[G4-O9-SAT g{gen:3d}/{N_GENS} | {dt:5.1f}s ({dt/gen:.2f}s/gen for ALL 9 lines!)]", flush=True)
            for ri, r in enumerate(runners):
                top_m = all_out[ri, int(np.argmax(all_out[ri, :, :, 0].mean(axis=1)))].mean(axis=0)
                print(f"   {r['arm_name']:27s} r{r['rep']}: top={top_m[0]:5.2f} vis={top_m[1]*100:3.0f}% sil={top_m[3]*100:3.0f}% | "
                      f"r2s={top_m[8]*100:3.0f}% r35s={top_m[9]*100:3.0f}% h=({top_m[13]:.1f}/{top_m[14]:.1f}/{top_m[15]:.1f}) | "
                      f"+c={top_m[16]:.1f} o6d={top_m[17]*100:3.0f}% o6th={top_m[18]*100:3.0f}%",
                      flush=True)

    val_dnas, val_seeds, val_arms, val_meta = [], [], [], []
    for arm_name, arm_id, n_dim in ARMS:
        for lbl, rep, dna_vec in arm_cands[arm_name]:
            val_dnas.append(np.repeat(dna_vec[None, :], len(VAL_SEEDS), axis=0))
            val_seeds.append(VAL_SEEDS)
            val_arms.append(np.full(len(VAL_SEEDS), arm_id, dtype=np.int32))
            val_meta.append((arm_name, arm_id, n_dim, lbl, rep, dna_vec))
    val_all = eval_multi(lib, np.vstack(val_dnas), np.concatenate(val_seeds), np.concatenate(val_arms), 32)
    val_all = val_all.reshape(len(val_meta), len(VAL_SEEDS), 22)

    champions = {}
    best_by_arm = {arm_name: (-1e9, None) for arm_name, _, _ in ARMS}
    for ci, (arm_name, arm_id, n_dim, lbl, rep, dna_vec) in enumerate(val_meta):
        vm = val_all[ci].mean(axis=0)
        sel_rows.append([arm_name, lbl, rep, float(vm[0]), float(vm[1]), float(vm[2]), float(vm[3]),
                         float(vm[7]), float(vm[8]), float(vm[9]),
                         float(vm[13]), float(vm[14]), float(vm[15]),
                         float(vm[16]), float(vm[17]), float(vm[18])])
        if float(vm[0]) > best_by_arm[arm_name][0]:
            best_by_arm[arm_name] = (float(vm[0]), (arm_id, n_dim, lbl, rep, dna_vec))

    for arm_name, _, _ in ARMS:
        best_vf, (arm_id, n_dim, ch_lbl, ch_rep, ch_dna) = best_by_arm[arm_name]
        np.save(RAW / f"champion_{arm_name}.npy", ch_dna)
        champions[arm_name] = {
            "arm_id": arm_id, "label": ch_lbl, "rep": ch_rep,
            "val_fit": best_vf, "net_bytes": n_dim * 4,
            "w_listen": decode_w(ch_dna[101:104], 8.0),
            "w_loop": decode_w(ch_dna[115:118], 8.0) if arm_id != 1 else [-6.0, 0.0, 0.0],
            "slow_ts": decode_slow_ts(ch_dna, arm_id),
        }
        print(f"[SEL-O9] {arm_name:27s} champ={ch_lbl} val_fit={best_vf:.3f} ({n_dim*4} B, slow={champions[arm_name]['slow_ts']})", flush=True)

    evo_seconds = time.perf_counter() - t_evo0
    with open(RES / "evolution.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "rep", "gen", "mean_fit", "top_fit", "vis_id_acc", "unseen_echo_cos", "ood_sil",
                    "social_early", "social_late", "ring_2s", "ring_35s",
                    "acc_hop0", "acc_hop1", "acc_hop2", "hops_d0", "hops_d1", "hops_d2",
                    "cols_grown", "new_obj_dir", "new_obj_think"])
        w.writerows(evo_rows)
    with open(RES / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "label", "rep", "val_fit", "vis_id_acc", "unseen_echo_cos", "ood_sil",
                    "social_late", "ring_2s", "ring_35s", "hops_d0", "hops_d1", "hops_d2",
                    "cols_grown", "new_obj_dir", "new_obj_think"])
        w.writerows(sel_rows)
    with open(RES / "g4_meta.json", "w") as f:
        json.dump({
            "backend": f"AutoDL-Blackwell-CUDA-Saturated ({gpu_name})",
            "evo_lives": len(ARMS) * N_REPS * N_GENS * POP * N_TR_SEEDS,
            "evo_seconds": evo_seconds,
            "champions": champions,
        }, f, indent=2)

    bundle = ROOT / "o9_bundle.tar.gz"
    with tarfile.open(bundle, "w:gz") as tf:
        for p in sorted(RAW.glob("*.npy")):
            tf.add(p, arcname=f"raw/{p.name}")
        for fn in ("evolution.csv", "selection.csv", "g4_meta.json"):
            tf.add(RES / fn, arcname=f"results/{fn}")
    print(f"[G4-O9-SAT DONE] ALL 748,800 lives evolved in {evo_seconds:.1f}s! Bundle -> {bundle}", flush=True)


if __name__ == "__main__":
    main()
