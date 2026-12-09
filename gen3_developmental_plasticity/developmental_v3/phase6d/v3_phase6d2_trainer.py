"""
Phase 6D-2 Strict Iso-Interaction Trainer (`developmental_plasticity_v3/phase6d/v3_phase6d2_trainer.py`).

Trains BOTH Phase 6D-2 experiments across 2 disjoint training seeds (`9600, 9700`, ZERO overlap with
sealed test seeds `8100..8104`), with STRICT `0`-episode rollout diff and `0` extra probe episodes:

  Exp 6D-2A — Zero-Extra-Probe REM-Distilled Sleep Pruning Homeostasis:
    - `Fixed_Expanded_Day0`         : (3b, 7f, 8s) = 1,832p from Day 0
    - `Homeostasis_RawPrune`        : (1,7,0)->(2,7,6)->(4,7,10)--[Raw Ward+Apoptosis]--> (3,7,8)=1,832p
    - `Homeostasis_DistilledPrune`  : (1,7,0)->(2,7,6)->(4,7,10)--[REM-Distilled Prune]--> (3,7,8)=1,832p
    Diagnostics 100% reuse Stage-2 elite waking `phi` traces (`0` extra simulator calls!).

  Exp 6D-2B — Regularized Positive-Causal-Gain Coaxial Torque-Wrist Organ Grafting:
    - `NoGraft_LegacyBody`          : 4-DoF Era-1 parent continued on Era-2 mixed suite (Legacy + Bayonet)
    - `Retrain_Scratch_NewBody`     : 5-DoF freshly initialized from scratch at Era 2
    - `NaiveRandomGraft`            : 5-DoF Era-1 parent + random bridge weights (Day-1 shock!)
    - `SleepGraft_Reg`              : 5-DoF Era-1 parent + bit-exact `0.0` graft + L2/L1 bridge shrinkage

Saves all checkpoints and provenance JSON to `results/developmental_v3/phase6d/`.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from developmental_v3.phase6d.v3_phase6d_ledger import (
    GlobalSimLedger,
    call_preserving_global_rng,
)
from developmental_v3.phase6d.v3_phase6d2_env_ops import (
    BayonetWorldSpec,
    CountedPhase6D2Env,
    Phase6D2Agent,
    Phase6D2Core,
    graft_torque_wrist_organ,
    grow_zero_shock_6d2,
    measure_open_loop_core_delta,
    ward_merge_and_apoptosis_zero_probe,
)
from developmental_v3.v3_arena_env import V3_REGIMES, V3WorldSpec
from developmental_v3.v3_latent_stack import train_v3_nominal_latent_stack

TRAIN_SEEDS = [9600, 9700]


def build_era1_train_suite() -> List[V3WorldSpec]:
    return [
        V3_REGIMES["Cup_Nominal"],
        V3_REGIMES["Cup_FragileGlass"],
        V3_REGIMES["Cup_HeavySlippery"],
        V3_REGIMES["Cup_EccentricLiquid"],
        V3_REGIMES["Drawer_Normal"],
        V3_REGIMES["Drawer_Sticky"],
        V3WorldSpec("Drawer_DelicateSticky", "drawer", "delicate_sticky", drawer_damping=8.5, drawer_frictionloss=2.2, damage_force_limit=62.0),
        V3_REGIMES["Peg_Nominal"],
        V3_REGIMES["Peg_OffsetPos"],
        V3_REGIMES["Peg_OffsetNeg"],
    ]


def build_era2_train_suite() -> List[Any]:
    return [
        V3_REGIMES["Cup_Nominal"],
        V3_REGIMES["Cup_FragileGlass"],
        V3_REGIMES["Cup_HeavySlippery"],
        V3_REGIMES["Drawer_Normal"],
        V3_REGIMES["Drawer_Sticky"],
        V3_REGIMES["Peg_Nominal"],
        BayonetWorldSpec("Bayonet_TwistPos", +1.0, twist_damping=0.18, twist_friction=0.16, damage_force_limit=65.0, cap_rgba=(0.12, 0.72, 0.85, 1.0)),
        BayonetWorldSpec("Bayonet_TwistNeg", -1.0, twist_damping=0.18, twist_friction=0.16, damage_force_limit=65.0, cap_rgba=(0.90, 0.55, 0.12, 1.0)),
        BayonetWorldSpec("Bayonet_TwistPos_Stiff", +1.0, twist_damping=0.22, twist_friction=0.19, damage_force_limit=65.0, cap_rgba=(0.10, 0.68, 0.82, 1.0)),
        BayonetWorldSpec("Bayonet_TwistNeg_Stiff", -1.0, twist_damping=0.22, twist_friction=0.19, damage_force_limit=65.0, cap_rgba=(0.88, 0.52, 0.10, 1.0)),
    ]


def eval_core_on_suite(
    env: CountedPhase6D2Env,
    jepa,
    jnet,
    base_net,
    twin_net,
    core: Phase6D2Core,
    worlds: List[Any],
    reset_base: int,
    enable_wrist_roll: bool,
    record_phis: bool = False,
    graft_reg: bool = False,
    bucket: str = "real_train",
) -> Tuple[float, int, int, Optional[np.ndarray]]:
    """
    Uniform closed-loop physical outcome fitness (ZERO fragile-index multipliers, ZERO stiffness masks!).
    Optionally returns recorded waking `phi_base` sequences from the ALREADY-COUNTED rollouts (`0` extra probes!).
    """
    ag = Phase6D2Agent(jepa, jnet, base_net, twin_net, core, use_wake_sleep=False, seed=reset_base)
    tot_fit = 0.0
    tot_succ = 0
    tot_dmg = 0
    phis: List[np.ndarray] = []
    for wi, w in enumerate(worlds):
        ag.reset_episode()
        out = env.rollout_world_6d2(
            w,
            ag.act,
            on_step_feedback=ag.on_step_feedback,
            reset_seed=reset_base + wi * 17,
            enable_wrist_roll=enable_wrist_roll,
            bucket=bucket,
        )
        tot_succ += int(out.success)
        tot_dmg += int(out.damaged)
        tot_fit += 2.2 * float(out.success) + 0.70 * float(out.progress_metric) - 1.60 * float(out.damaged)
        if record_phis:
            phis.append(ag.export_episode_phi())
    if graft_reg:
        tot_fit -= core.graft_weight_reg_penalty(l2_w=0.06, l1_w=0.012)
    phi_arr = np.stack(phis, axis=0) if record_phis else None
    return float(tot_fit / max(1, len(worlds))), tot_succ, tot_dmg, phi_arr


# Worker-global context for fast, bit-deterministic `fork` ES candidate evaluation (1 thread/worker!)
_ES_CTX: Dict[str, Any] = {}


def _es_eval_worker(task: Tuple[int, np.ndarray, int]) -> Tuple[int, float, int]:
    pi, flat_w, reset_base = task
    torch.set_num_threads(1)
    ctx = _ES_CTX
    cand = copy.deepcopy(ctx["core_template"])
    cand.set_flat_params(flat_w)
    local_env = CountedPhase6D2Env(seed=ctx["env_seed"], horizon=90, ledger=GlobalSimLedger())
    f_val, _, _, _ = eval_core_on_suite(
        local_env,
        ctx["jepa"], ctx["jnet"], ctx["base_net"], ctx["twin_net"],
        cand, ctx["worlds"],
        reset_base=reset_base,
        enable_wrist_roll=ctx["enable_wrist_roll"],
        record_phis=False,
        graft_reg=ctx["graft_reg"],
    )
    return pi, f_val, local_env.ledger.real_train_episodes


def run_es_stage(
    env: CountedPhase6D2Env,
    jepa,
    jnet,
    base_net,
    twin_net,
    core: Phase6D2Core,
    worlds: List[Any],
    n_gens: int,
    pop_size: int,
    sigma_start: float,
    sigma_end: float,
    lr: float,
    stage_seed: int,
    enable_wrist_roll: bool,
    graft_reg: bool = False,
    record_final_phis: bool = False,
    n_workers: int = 12,
) -> Tuple[Phase6D2Core, Dict[str, Any], Optional[np.ndarray]]:
    """
    Antithetic OpenAI-ES with elitist recheck on IDENTICAL rollout schedule across every arm!
    Every generation executes EXACTLY `(pop_size + 1) * len(worlds)` counted real episodes.
    """
    assert pop_size % 2 == 0
    rng = np.random.default_rng(int(stage_seed))
    theta = core.get_flat_params()
    best_theta = theta.copy()
    D = theta.shape[0]
    m_adam = np.zeros(D, dtype=np.float64)
    v_adam = np.zeros(D, dtype=np.float64)
    best_fit = -1e9
    best_succ = 0
    best_dmg = len(worlds)
    final_phis: Optional[np.ndarray] = None

    _ES_CTX.clear()
    _ES_CTX.update({
        "core_template": copy.deepcopy(core),
        "env_seed": env.seed,
        "jepa": jepa,
        "jnet": jnet,
        "base_net": base_net,
        "twin_net": twin_net,
        "worlds": worlds,
        "enable_wrist_roll": enable_wrist_roll,
        "graft_reg": graft_reg,
    })

    use_pool = int(n_workers) > 1
    ctx_mp = mp.get_context("fork") if use_pool else None
    pool = ctx_mp.Pool(processes=min(int(n_workers), pop_size)) if use_pool else None
    try:
        for g in range(n_gens):
            frac = g / float(max(1, n_gens - 1))
            sigma = sigma_start + (sigma_end - sigma_start) * frac
            half = pop_size // 2
            eps_half = rng.normal(0.0, 1.0, size=(half, D))
            eps = np.concatenate([eps_half, -eps_half], axis=0)

            fits = np.zeros(pop_size, dtype=np.float64)
            tasks = [
                (pi, theta + sigma * eps[pi], stage_seed * 100 + g * 200 + pi * 3)
                for pi in range(pop_size)
            ]
            if pool is not None:
                results = pool.map(_es_eval_worker, tasks)
                for pi, f_val, n_ep in results:
                    fits[pi] = f_val
                    env.ledger.record("real_train", n_ep, n_ep * env.horizon)
            else:
                for pi, flat_w, rbase in tasks:
                    cand = copy.deepcopy(core)
                    cand.set_flat_params(flat_w)
                    f_val, _, _, _ = eval_core_on_suite(
                        env, jepa, jnet, base_net, twin_net, cand, worlds,
                        reset_base=rbase,
                        enable_wrist_roll=enable_wrist_roll,
                        record_phis=False,
                        graft_reg=graft_reg,
                    )
                    fits[pi] = f_val

            # Centered rank shaping
            ranks = np.argsort(np.argsort(fits)).astype(np.float64)
            shaped = (ranks / max(1.0, pop_size - 1.0)) - 0.5
            grad = (shaped[:, None] * eps).mean(axis=0) / max(sigma, 1e-6)
            m_adam = 0.85 * m_adam + 0.15 * grad
            v_adam = 0.99 * v_adam + 0.01 * (grad ** 2)
            m_hat = m_adam / (1.0 - 0.85 ** (g + 1))
            v_hat = v_adam / (1.0 - 0.99 ** (g + 1))
            theta = theta + lr * m_hat / (np.sqrt(v_hat) + 1e-6)

            # Counted elitist evaluation of updated `theta` (and capture waking phis of the exact winning elite!)
            cur_core = copy.deepcopy(core)
            cur_core.set_flat_params(theta)
            e_fit, e_succ, e_dmg, e_phis = eval_core_on_suite(
                env, jepa, jnet, base_net, twin_net, cur_core, worlds,
                reset_base=stage_seed * 100 + g * 200 + 999,
                enable_wrist_roll=enable_wrist_roll,
                record_phis=bool(record_final_phis),
                graft_reg=graft_reg,
            )
            if e_fit >= best_fit:
                best_fit = e_fit
                best_succ = e_succ
                best_dmg = e_dmg
                best_theta = theta.copy()
                if record_final_phis:
                    final_phis = e_phis
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    out_core = copy.deepcopy(core)
    out_core.set_flat_params(best_theta)
    return out_core, {"best_fit": round(best_fit, 4), "best_succ": best_succ, "best_dmg": best_dmg}, final_phis


def save_core_ckpt(core: Phase6D2Core, path: str, meta: Dict[str, Any]) -> None:
    torch.save({
        "topology": {
            "n_branches": core.n_branches,
            "h_fast": core.h_fast,
            "h_slow": core.h_slow,
            "graft_in_dim": core.graft_in_dim,
            "graft_act_dim": core.graft_act_dim,
        },
        "param_count": core.param_count(),
        "state_dict": core.state_dict(),
        "meta": meta,
    }, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="results/developmental_v3/phase6d")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(int(args.threads))
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.time()

    cpu0 = torch.get_rng_state().clone()
    cuda0 = [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else None

    era1_worlds = build_era1_train_suite()
    era2_worlds = build_era2_train_suite()
    provenance: Dict[str, Any] = {
        "train_seeds": TRAIN_SEEDS,
        "nominal_fit_threads": int(args.threads),
        "exp_6d2a_arms": ["Fixed_Expanded_Day0", "Homeostasis_RawPrune", "Homeostasis_DistilledPrune"],
        "exp_6d2b_arms": ["NoGraft_LegacyBody", "Retrain_Scratch_NewBody", "NaiveRandomGraft", "SleepGraft_Reg"],
        "per_seed": {},
    }

    for seed in TRAIN_SEEDS:
        t_s = time.time()
        nom_ledger = GlobalSimLedger()
        nom_env = CountedPhase6D2Env(seed=seed, horizon=90, ledger=nom_ledger)
        jepa, jnet, base_net, twin_net, nom_stats = call_preserving_global_rng(
            lambda s=seed: train_v3_nominal_latent_stack(nom_env, seed=s)
        )
        print(f"\n[6D-2 Trainer] Seed {seed}: nominal stack fitted ({nom_ledger.nominal_fit_episodes} eps)", flush=True)

        # ======================================================================
        # Exp 6D-2A: Zero-Extra-Probe REM-Distilled Sleep Pruning Homeostasis
        # ======================================================================
        a_records: Dict[str, Any] = {}
        stage_gens = [6, 6, 6, 6]   # 24 gens total per arm -> exact 3,130 real episodes/arm!
        stage_sigs = [(0.14, 0.08), (0.11, 0.06), (0.09, 0.05), (0.07, 0.03)]
        pop_a = 12
        distilled_parent_core: Optional[Phase6D2Core] = None

        for arm in ["Fixed_Expanded_Day0", "Homeostasis_RawPrune", "Homeostasis_DistilledPrune"]:
            t_arm = time.time()
            arm_ledger = GlobalSimLedger()
            env_a = CountedPhase6D2Env(seed=seed, horizon=90, ledger=arm_ledger)
            events: List[Dict[str, Any]] = []

            if arm == "Fixed_Expanded_Day0":
                core = Phase6D2Core(3, 7, 8, seed=seed + 101)
            else:
                core = Phase6D2Core(1, 7, 0, seed=seed + 101)

            # Matched initial anchor evaluation (10 counted episodes)
            init_fit, init_s, init_d, _ = eval_core_on_suite(
                env_a, jepa, jnet, base_net, twin_net, core, era1_worlds,
                reset_base=seed * 1000 + 1, enable_wrist_roll=False,
            )

            stage_logs: List[Dict[str, Any]] = []
            for st_idx, (ng, (s0, s1)) in enumerate(zip(stage_gens, stage_sigs)):
                want_phis = bool((arm != "Fixed_Expanded_Day0") and (st_idx == 2))
                core, st_stat, stage_phis = run_es_stage(
                    env_a, jepa, jnet, base_net, twin_net, core, era1_worlds,
                    n_gens=ng, pop_size=pop_a, sigma_start=s0, sigma_end=s1, lr=0.045,
                    stage_seed=seed * 10 + st_idx + 1,
                    enable_wrist_roll=False,
                    graft_reg=False,
                    record_final_phis=want_phis,
                )
                stage_logs.append({"stage": st_idx, "params": core.param_count(), **st_stat})

                if arm != "Fixed_Expanded_Day0" and st_idx == 0:
                    c_next = grow_zero_shock_6d2(core, 2, 6, seed=seed + 201)
                    d_g = measure_open_loop_core_delta(core, c_next, np.zeros((1, 20, 36), dtype=np.float32))
                    assert d_g <= 1e-6, f"Sleep 1 growth shock {d_g}"
                    events.append({"event": "sleep_grow_1", "to": "(2,7,6)", "params": c_next.param_count(), "open_loop_max_delta": d_g, "extra_probe_episodes": 0})
                    core = c_next
                elif arm != "Fixed_Expanded_Day0" and st_idx == 1:
                    c_next = grow_zero_shock_6d2(core, 4, 10, seed=seed + 202)
                    d_g = measure_open_loop_core_delta(core, c_next, np.zeros((1, 20, 36), dtype=np.float32))
                    assert d_g <= 1e-6, f"Sleep 2 growth shock {d_g}"
                    events.append({"event": "sleep_grow_2", "to": "(4,7,10)", "params": c_next.param_count(), "open_loop_max_delta": d_g, "extra_probe_episodes": 0})
                    core = c_next
                elif arm != "Fixed_Expanded_Day0" and st_idx == 2:
                    assert stage_phis is not None
                    # Save pre-prune parent checkpoint for wakeup-shock audit!
                    save_core_ckpt(core, os.path.join(args.out_dir, f"v3_6d2a_{arm}_preprune_seed{seed}.pt"), {"seed": seed, "arm": arm, "stage": "pre_prune"})
                    use_distill = (arm == "Homeostasis_DistilledPrune")
                    c_pruned, p_info = ward_merge_and_apoptosis_zero_probe(
                        core, stage_phis, target_branches=3, target_h_slow=8,
                        distill_rem=use_distill, seed=seed + 203,
                    )
                    assert c_pruned.param_count() == 1832
                    if use_distill:
                        assert p_info["post_distill_action_max_delta"] < 0.15 * p_info["raw_prune_action_max_delta"], f"Distill did not achieve >6.7x shock compression: {p_info}"
                        print(f"    [REM-Distill s{seed}] raw_act_max={p_info['raw_prune_action_max_delta']:.4f} -> post_max={p_info['post_distill_action_max_delta']:.4f} p99={p_info['post_distill_action_p99_delta']:.4f} mean={p_info['post_distill_action_mean_delta']:.5f}", flush=True)
                    # Save immediate post-prune checkpoint (BEFORE Stage-3 recovery!)
                    save_core_ckpt(c_pruned, os.path.join(args.out_dir, f"v3_6d2a_{arm}_postprune_seed{seed}.pt"), {"seed": seed, "arm": arm, "stage": "post_prune", **p_info})
                    events.append({"event": "sleep_prune_3", "to": "(3,7,8)", "params": c_pruned.param_count(), **p_info})
                    core = c_pruned

            assert core.param_count() == 1832
            ckpt_path = os.path.join(args.out_dir, f"v3_6d2a_{arm}_seed{seed}.pt")
            save_core_ckpt(core, ckpt_path, {"seed": seed, "arm": arm, "stage_logs": stage_logs, "events": events})
            if arm == "Homeostasis_DistilledPrune":
                distilled_parent_core = copy.deepcopy(core)

            a_records[arm] = {
                "final_params": core.param_count(),
                "init_eval": {"fit": round(init_fit, 4), "succ": init_s, "dmg": init_d},
                "stage_logs": stage_logs,
                "events": events,
                "ledger": arm_ledger.to_dict(),
                "elapsed_s": round(time.time() - t_arm, 2),
                "checkpoint": ckpt_path,
            }
            print(
                f"  [6D-2A s{seed}] {arm:28s} eps={arm_ledger.real_train_episodes} params={core.param_count()} "
                f"final=({stage_logs[-1]['best_succ']}/10, d{stage_logs[-1]['best_dmg']}, fit={stage_logs[-1]['best_fit']}) "
                f"({time.time()-t_arm:.1f}s)",
                flush=True,
            )

        # Verify strict 0-episode diff across all 3 Exp 6D-2A arms!
        eps_6d2a = [a_records[a]["ledger"]["real_train_episodes"] for a in a_records]
        assert len(set(eps_6d2a)) == 1, f"6D-2A rollout parity violated: {eps_6d2a}"

        # ======================================================================
        # Exp 6D-2B: Regularized Coaxial Torque-Wrist Organ Grafting
        # ======================================================================
        assert distilled_parent_core is not None
        b_records: Dict[str, Any] = {}
        n_gens_b = 22
        pop_b = 12  # Exact 22 * (12 + 1) * 10 + 10 = 2,870 real episodes per arm!

        for arm in ["NoGraft_LegacyBody", "Retrain_Scratch_NewBody", "NaiveRandomGraft", "SleepGraft_Reg"]:
            t_arm = time.time()
            arm_ledger = GlobalSimLedger()
            env_b = CountedPhase6D2Env(seed=seed + 500, horizon=90, ledger=arm_ledger)
            enable_roll = (arm != "NoGraft_LegacyBody")
            use_reg = (arm == "SleepGraft_Reg")

            if arm == "NoGraft_LegacyBody":
                core_b = copy.deepcopy(distilled_parent_core)
                day1_delta = 0.0
            elif arm == "Retrain_Scratch_NewBody":
                core_b = Phase6D2Core(3, 7, 8, graft_in_dim=8, graft_act_dim=1, seed=seed + 601)
                day1_delta = measure_open_loop_core_delta(distilled_parent_core, core_b, np.zeros((1, 20, 36), dtype=np.float32))
            elif arm == "NaiveRandomGraft":
                core_b = graft_torque_wrist_organ(distilled_parent_core, zero_shock=False, seed=seed + 602)
                day1_delta = measure_open_loop_core_delta(distilled_parent_core, core_b, np.zeros((1, 20, 36), dtype=np.float32))
            else:
                core_b = graft_torque_wrist_organ(distilled_parent_core, zero_shock=True, seed=seed + 603)
                day1_delta = measure_open_loop_core_delta(distilled_parent_core, core_b, np.zeros((1, 20, 36), dtype=np.float32))
                assert day1_delta <= 1e-6, f"Zero-shock graft violated: {day1_delta}"

            # Save Day-1 pre-Era-2 checkpoint (for held-out Day-1 wakeup zero-flip test!)
            day1_ckpt = os.path.join(args.out_dir, f"v3_6d2b_{arm}_day1_seed{seed}.pt")
            save_core_ckpt(core_b, day1_ckpt, {"seed": seed, "arm": arm, "stage": "day1", "day1_open_loop_delta": day1_delta})

            # Matched Day-1 anchor evaluation (10 counted episodes)
            init_fit, init_s, init_d, _ = eval_core_on_suite(
                env_b, jepa, jnet, base_net, twin_net, core_b, era2_worlds,
                reset_base=seed * 2000 + 1, enable_wrist_roll=enable_roll, graft_reg=use_reg,
            )

            core_b, st_b, _ = run_es_stage(
                env_b, jepa, jnet, base_net, twin_net, core_b, era2_worlds,
                n_gens=n_gens_b, pop_size=pop_b, sigma_start=0.13, sigma_end=0.035, lr=0.05,
                stage_seed=seed * 20 + 7,
                enable_wrist_roll=enable_roll,
                graft_reg=use_reg,
            )
            ckpt_b = os.path.join(args.out_dir, f"v3_6d2b_{arm}_seed{seed}.pt")
            save_core_ckpt(core_b, ckpt_b, {"seed": seed, "arm": arm, "day1_open_loop_delta": day1_delta, "era2_stat": st_b})

            b_records[arm] = {
                "final_params": core_b.param_count(),
                "day1_open_loop_delta": round(float(day1_delta), 8),
                "init_eval": {"fit": round(init_fit, 4), "succ": init_s, "dmg": init_d},
                "era2_final": st_b,
                "graft_reg_penalty_final": round(core_b.graft_weight_reg_penalty(0.06, 0.012), 5),
                "ledger": arm_ledger.to_dict(),
                "elapsed_s": round(time.time() - t_arm, 2),
                "day1_checkpoint": day1_ckpt,
                "checkpoint": ckpt_b,
            }
            print(
                f"  [6D-2B s{seed}] {arm:24s} eps={arm_ledger.real_train_episodes} params={core_b.param_count()} "
                f"day1_d={day1_delta:.2e} final=({st_b['best_succ']}/10, d{st_b['best_dmg']}, fit={st_b['best_fit']}) "
                f"({time.time()-t_arm:.1f}s)",
                flush=True,
            )

        eps_6d2b = [b_records[a]["ledger"]["real_train_episodes"] for a in b_records]
        assert len(set(eps_6d2b)) == 1, f"6D-2B rollout parity violated: {eps_6d2b}"

        provenance["per_seed"][str(seed)] = {
            "nominal_fit_ledger": nom_ledger.to_dict(),
            "nominal_stats": nom_stats,
            "exp_6d2a": a_records,
            "exp_6d2b": b_records,
            "seed_elapsed_s": round(time.time() - t_s, 2),
        }

    cpu1 = torch.get_rng_state().clone()
    cuda1 = [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else None
    assert torch.equal(cpu0, cpu1) and (cuda0 is None or all(torch.equal(a, b) for a, b in zip(cuda0, cuda1)))
    provenance["global_cpu_rng_preserved"] = True
    provenance["global_cuda_rng_preserved"] = True
    provenance["total_elapsed_s"] = round(time.time() - t_all, 2)

    out_prov = os.path.join(args.out_dir, "v3_6d2_training_provenance.json")
    with open(out_prov, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)
    print(f"\n[6D-2 Trainer] ALL DONE in {time.time()-t_all:.1f}s -> {out_prov}", flush=True)


if __name__ == "__main__":
    main()
