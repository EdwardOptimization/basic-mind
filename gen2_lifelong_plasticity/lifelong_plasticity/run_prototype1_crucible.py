"""
Step 2 Benchmark: Prototype 1 Real MuJoCo Continuous-Contact Lifelong Plasticity Crucible.

Protocol (5 seeds, ZERO task IDs, ZERO task boundaries, ZERO ground-truth physics labels):
  1. Offline slow base pretraining ONLY on `Nominal` episodes (shared identical weights for ALL methods).
  2. Sequential lifelong deployment stream:
       Nominal (2 warm episodes) -> A_MotorDegrade (3 eps) -> B_EccentricLoad (3 eps)
                                 -> C_FragileGlass (3 eps) -> D_FalseFriendHeavy (3 eps)
     All methods observe the EXACT SAME 28D entangled raw sensory stream and receive the EXACT SAME
     observable directional sensory error signal `dir_err_seq` during each online episode.
  3. Frozen post-lifelong evaluation (10 fresh noisy episodes per regime across all 5 regimes,
     ZERO task IDs, ZERO test-time updates) measuring:
       - 3-shot immediate adaptation success (plasticity)
       - Post-lifelong retention across Nominal, A, B, C, D (stability / catastrophic forgetting)
       - C_FragileGlass crush rate AFTER adapting to visually ~90% identical D_FalseFriendHeavy!
"""

from __future__ import annotations

import json
import os
import pathlib
import time
from typing import Dict, List, Tuple
import numpy as np
import torch

from lifelong_plasticity.contact_crucible_env import (
    ContactCrucibleEnv,
    LIFELONG_ORDER,
    REGIMES,
)
from lifelong_plasticity.dendritic_plasticity_net import (
    BaseMLPPolicy,
    DendriticPlasticityNet,
    LHBMHalfspacePolicy,
    OnlineAdamPolicy,
    OnlineLoRAPolicy,
    PlasticityConfig,
    train_nominal_slow_base,
)


def _nominal_teacher_policy(obs: np.ndarray) -> np.ndarray:
    """Smooth nominal PD controller used ONLY to generate offline Nominal pretraining trajectories."""
    rem_x = obs[8] / 4.0
    ez = obs[9] / 8.0
    vx = obs[6] / 0.5
    vz = obs[7] / 0.5
    v_des_x = float(np.clip(1.4 * rem_x, -0.08, 0.18))
    fx = 2.6 + 10.0 * (v_des_x - vx)
    if rem_x <= 0.008:
        fx = 5.0 * (v_des_x - vx)
    fz = 8.0 + 55.0 * ez - 8.0 * vz
    return np.array([fx, fz], dtype=np.float64)


def _collect_nominal_dataset(env: ContactCrucibleEnv, seed: int, n_eps: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 101)
    xs, ys = [], []
    for _ in range(n_eps):
        out = env.rollout("Nominal", _nominal_teacher_policy, rng, noise_std=0.04)
        xs.append(out.obs_seq)
        ys.append(out.act_seq)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _eval_policy_on_regime(
    env: ContactCrucibleEnv,
    act_fn,
    regime: str,
    seed: int,
    n_eval: int = 10,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    succs, crushes, errs, pks, step_ms = [], [], [], [], []
    for _ in range(n_eval):
        def timed_act(obs: np.ndarray) -> np.ndarray:
            t0 = time.perf_counter()
            u = act_fn(obs)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            return u
        out = env.rollout(regime, timed_act, rng, noise_std=0.03)
        succs.append(1.0 if out.success else 0.0)
        crushes.append(1.0 if out.crushed else 0.0)
        errs.append(out.pos_error_x)
        pks.append(out.peak_contact_force)
    return {
        "success": float(np.mean(succs)),
        "crush": float(np.mean(crushes)),
        "pos_err": float(np.mean(errs)),
        "peak_force": float(np.mean(pks)),
        "p95_ms": float(np.percentile(step_ms, 95)) if step_ms else 0.0,
    }


def _run_method_seed(
    method_name: str,
    env: ContactCrucibleEnv,
    base_net: BaseMLPPolicy,
    seed: int,
    k_adapt_eps: int = 3,
    n_eval: int = 10,
) -> Dict[str, object]:
    torch.manual_seed(seed + 500)
    rng_stream = np.random.default_rng(seed + 2020)

    if method_name == "FrozenSlowBase":
        def act_fn(o):
            with torch.no_grad():
                return base_net(torch.as_tensor(o, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy().astype(np.float64)
        upd_fn = lambda out: None
        recruits_fn = lambda: 0
    elif method_name == "LHBMCoreV2_Halfspace":
        pol = LHBMHalfspacePolicy(base_net, seed=seed)
        act_fn = pol.act
        upd_fn = lambda out: pol.update(out.obs_seq, out.act_seq, out.dir_err_seq, out.crushed, out.success)
        recruits_fn = lambda: 0
    elif method_name == "OnlineAdam_Full":
        pol = OnlineAdamPolicy(base_net, lr=2.5e-3, grad_steps=8)
        act_fn = pol.act
        upd_fn = lambda out: pol.update(out.obs_seq, out.act_seq, out.dir_err_seq, out.success)
        recruits_fn = lambda: 0
    elif method_name == "OnlineLoRA_Rank4":
        pol = OnlineLoRAPolicy(base_net, rank=4, lr=1.0e-2, grad_steps=10)
        act_fn = pol.act
        upd_fn = lambda out: pol.update(out.obs_seq, out.act_seq, out.dir_err_seq, out.success)
        recruits_fn = lambda: 0
    elif method_name == "Abl_DenseLocal_NoSparse":
        cfg = PlasticityConfig(use_sparse_kwta=False, use_stiffness=True, use_conflict_split=False)
        pol = DendriticPlasticityNet(base_net, cfg=cfg, seed=seed)
        act_fn = pol.act
        upd_fn = lambda out: pol.online_plasticity_update(out.obs_seq, out.dir_err_seq, out.success)
        recruits_fn = lambda: pol.recruited_events
    elif method_name == "Abl_Sparse_NoStiff_NoSplit":
        cfg = PlasticityConfig(use_sparse_kwta=True, use_stiffness=False, use_conflict_split=False)
        pol = DendriticPlasticityNet(base_net, cfg=cfg, seed=seed)
        act_fn = pol.act
        upd_fn = lambda out: pol.online_plasticity_update(out.obs_seq, out.dir_err_seq, out.success)
        recruits_fn = lambda: pol.recruited_events
    elif method_name == "Abl_Sparse_Stiff_NoSplit":
        cfg = PlasticityConfig(use_sparse_kwta=True, use_stiffness=True, use_conflict_split=False)
        pol = DendriticPlasticityNet(base_net, cfg=cfg, seed=seed)
        act_fn = pol.act
        upd_fn = lambda out: pol.online_plasticity_update(out.obs_seq, out.dir_err_seq, out.success)
        recruits_fn = lambda: pol.recruited_events
    elif method_name == "Proto1_DendriticPlasticity_Full":
        cfg = PlasticityConfig(use_sparse_kwta=True, use_stiffness=True, use_conflict_split=True)
        pol = DendriticPlasticityNet(base_net, cfg=cfg, seed=seed)
        act_fn = pol.act
        upd_fn = lambda out: pol.online_plasticity_update(out.obs_seq, out.dir_err_seq, out.success)
        recruits_fn = lambda: pol.recruited_events
    else:
        raise ValueError(f"Unknown method: {method_name}")

    # 1. Brief Nominal warm interaction (verifies surprise gate -> zero drift on nominal!)
    for _ in range(2):
        out_n = env.rollout("Nominal", act_fn, rng_stream, noise_std=0.03)
        upd_fn(out_n)

    # 2. Sequential lifelong stream: 3 episodes per regime, NO task IDs, NO task boundaries!
    immediate_adapt: Dict[str, float] = {}
    for idx_r, r_name in enumerate(LIFELONG_ORDER):
        for _ in range(k_adapt_eps):
            out = env.rollout(r_name, act_fn, rng_stream, noise_std=0.03)
            upd_fn(out)
        # Measure immediate 3-shot plasticity right after adapting to this regime
        ev_imm = _eval_policy_on_regime(env, act_fn, r_name, seed=seed * 100 + 700 + idx_r, n_eval=n_eval)
        immediate_adapt[r_name] = ev_imm["success"]

    # 3. Frozen post-lifelong evaluation across ALL 5 regimes (ZERO test-time updates!)
    final_eval: Dict[str, Dict[str, float]] = {}
    for idx_r, r_name in enumerate(("Nominal",) + LIFELONG_ORDER):
        final_eval[r_name] = _eval_policy_on_regime(env, act_fn, r_name, seed=seed * 100 + 900 + idx_r, n_eval=n_eval)

    mean_imm = float(np.mean([immediate_adapt[r] for r in LIFELONG_ORDER]))
    mean_ret_ood = float(np.mean([final_eval[r]["success"] for r in LIFELONG_ORDER]))
    mean_ret_all = float(np.mean([final_eval[r]["success"] for r in ("Nominal",) + LIFELONG_ORDER]))
    forgetting = float(np.mean([max(0.0, immediate_adapt[r] - final_eval[r]["success"]) for r in LIFELONG_ORDER]))
    p95_ms = float(np.mean([final_eval[r]["p95_ms"] for r in ("Nominal",) + LIFELONG_ORDER]))

    return {
        "immediate_adapt": immediate_adapt,
        "final_eval": final_eval,
        "mean_3shot_plasticity": mean_imm,
        "mean_final_ood_retention": mean_ret_ood,
        "mean_final_all5": mean_ret_all,
        "mean_forgetting": forgetting,
        "fragile_final_crush": final_eval["C_FragileGlass"]["crush"],
        "recruited_events": recruits_fn(),
        "p95_step_ms": p95_ms,
    }


def main() -> None:
    seeds = [7000, 7001, 7002, 7003, 7004]
    methods = [
        "FrozenSlowBase",
        "LHBMCoreV2_Halfspace",
        "OnlineAdam_Full",
        "OnlineLoRA_Rank4",
        "Abl_DenseLocal_NoSparse",
        "Abl_Sparse_NoStiff_NoSplit",
        "Abl_Sparse_Stiff_NoSplit",
        "Proto1_DendriticPlasticity_Full",
    ]

    all_per_seed: Dict[str, List[Dict[str, object]]] = {m: [] for m in methods}
    for s in seeds:
        env = ContactCrucibleEnv(seed=s, horizon=80)
        X_nom, Y_nom = _collect_nominal_dataset(env, seed=s, n_eps=32)
        base_net = train_nominal_slow_base(X_nom, Y_nom, seed=s, epochs=160, device="cpu")
        for m in methods:
            res = _run_method_seed(m, env, base_net, seed=s, k_adapt_eps=3, n_eval=10)
            all_per_seed[m].append(res)

    print("\n=== Prototype 1: Real MuJoCo 4.0 Continuous-Contact Lifelong Crucible (5 seeds, 3 eps/regime, ZERO task IDs) ===")
    hdr = (
        f"{'Method':33s} | {'3ShPlst':>7s} | {'NomRet':>6s} | {'A_Motr':>6s} | {'B_Load':>6s} | "
        f"{'C_Frag':>6s} | {'D_FFHv':>6s} | {'All5':>6s} | {'Forget':>6s} | {'C_Crsh':>6s} | {'p95ms':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))

    summary: Dict[str, Dict[str, float]] = {}
    for m in methods:
        rows = all_per_seed[m]
        agg = {
            "mean_3shot_plasticity": float(np.mean([r["mean_3shot_plasticity"] for r in rows])),
            "Nominal": float(np.mean([r["final_eval"]["Nominal"]["success"] for r in rows])),
            "A_MotorDegrade": float(np.mean([r["final_eval"]["A_MotorDegrade"]["success"] for r in rows])),
            "B_EccentricLoad": float(np.mean([r["final_eval"]["B_EccentricLoad"]["success"] for r in rows])),
            "C_FragileGlass": float(np.mean([r["final_eval"]["C_FragileGlass"]["success"] for r in rows])),
            "D_FalseFriendHeavy": float(np.mean([r["final_eval"]["D_FalseFriendHeavy"]["success"] for r in rows])),
            "mean_final_all5": float(np.mean([r["mean_final_all5"] for r in rows])),
            "mean_forgetting": float(np.mean([r["mean_forgetting"] for r in rows])),
            "fragile_final_crush": float(np.mean([r["fragile_final_crush"] for r in rows])),
            "recruited_events": float(np.mean([r["recruited_events"] for r in rows])),
            "p95_step_ms": float(np.mean([r["p95_step_ms"] for r in rows])),
        }
        summary[m] = agg
        print(
            f"{m:33s} | {agg['mean_3shot_plasticity']*100:6.1f}% | {agg['Nominal']*100:5.1f}% | "
            f"{agg['A_MotorDegrade']*100:5.1f}% | {agg['B_EccentricLoad']*100:5.1f}% | "
            f"{agg['C_FragileGlass']*100:5.1f}% | {agg['D_FalseFriendHeavy']*100:5.1f}% | "
            f"{agg['mean_final_all5']*100:5.1f}% | {agg['mean_forgetting']*100:5.1f}% | "
            f"{agg['fragile_final_crush']*100:5.1f}% | {agg['p95_step_ms']:6.3f}"
        )

    out_dir = pathlib.Path("results/lifelong_plasticity")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "prototype1_crucible_results.json"
    with open(out_path, "w") as f:
        json.dump({"seeds": seeds, "summary_mean": summary, "per_seed": all_per_seed}, f, indent=2)
    print(f"\nSaved to {out_path.resolve()}")


if __name__ == "__main__":
    main()
