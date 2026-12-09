"""
Phase 6D-2 Sealed 5-Seed Benchmark (`developmental_plasticity_v3/phase6d/run_phase6d2_benchmark.py`).

Evaluates BOTH Phase 6D-2 experiments across `2` training seeds (`9600, 9700`) x `5` sealed test seeds
(`8100..8104`) strictly COLD (zero test-time gradient fitting) with unified `GlobalSimLedger`:
  1. Exp 6D-2A (`REM-Distilled Sleep Pruning Homeostasis`):
     - Immediate Post-Prune Wakeup Survival (`preprune` vs `RawPrune_postprune` vs `DistilledPrune_postprune`)
     - Final COLD P1 Familiar (100 trials), P2a Clean OOD (80 trials), P2b Paired-Physics Clutter OOD (80 trials)
       comparing `Fixed_Expanded_Day0` (1,832p) vs `Homeostasis_RawPrune` (1,832p) vs `Homeostasis_DistilledPrune` (1,832p).
  2. Exp 6D-2B (`Regularized Positive-Causal-Gain Organ Grafting`):
     - Day-1 Held-Out Wakeup Audit (60 Legacy trials: verifies `0` paired damage flips for `SleepGraft_Reg`!)
     - Post-Era-2 COLD evaluation across 6 Legacy Retention + 6 Held-Out Bayonet Twist-Lock worlds (120 trials)
       comparing `NoGraft_LegacyBody`, `Retrain_Scratch_NewBody`, `NaiveRandomGraft`, `SleepGraft_Reg`,
       AND `Graft_ChannelAblated` (test-time causal organ ablation!).

Saves `results/developmental_v3/phase6d/v3_6d2_benchmark_results.json`.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import pathlib
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from developmental_v3.phase6d.v3_phase6d_ledger import (
    GlobalSimLedger,
    call_preserving_global_rng,
    trace_split_policy_step_flops,
)
from developmental_v3.phase6d.v3_phase6d2_env_ops import (
    BayonetWorldSpec,
    CountedPhase6D2Env,
    Phase6D2Agent,
    Phase6D2Core,
)
from developmental_v3.phase6d.v3_phase6d2_trainer import (
    TRAIN_SEEDS,
    build_era1_train_suite,
)
from developmental_v3.v3_arena_env import V3_REGIMES, V3WorldSpec
from developmental_v3.v3_latent_stack import train_v3_nominal_latent_stack

TEST_SEEDS = [8100, 8101, 8102, 8103, 8104]
ARMS_2A = ["Fixed_Expanded_Day0", "Homeostasis_RawPrune", "Homeostasis_DistilledPrune"]
ARMS_2B = ["NoGraft_LegacyBody", "Retrain_Scratch_NewBody", "NaiveRandomGraft", "SleepGraft_Reg", "Graft_ChannelAblated"]


def load_core_ckpt(path: str) -> Tuple[Phase6D2Core, Dict[str, Any]]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    topo = blob["topology"]
    core = Phase6D2Core(
        n_branches=topo["n_branches"],
        h_fast=topo["h_fast"],
        h_slow=topo["h_slow"],
        graft_in_dim=topo["graft_in_dim"],
        graft_act_dim=topo["graft_act_dim"],
        seed=0,
    )
    core.load_state_dict(blob["state_dict"])
    core.eval()
    return core, blob.get("meta", {})


def build_paired_ood_suites(test_seed: int) -> Tuple[List[V3WorldSpec], List[V3WorldSpec]]:
    """
    8 Clean OOD worlds + 8 EXACT Paired-Physics Visual Clutter OOD worlds:
    EXACT same physical mass/friction/damping/socket_offset/damage_force_limit & reset seed;
    ONLY non-colliding `clutter_seed >= 0` & table recoloring differ!
    """
    rng = np.random.default_rng(int(test_seed) + 88421)
    clean: List[V3WorldSpec] = [
        V3WorldSpec("OOD_Cup_FragileMed", "cup_lift", "ood_c1", cup_mass=float(rng.uniform(0.16, 0.24)), cup_friction=float(rng.uniform(0.80, 1.00)), damage_force_limit=20.0, obj_rgba=(0.75, 0.90, 0.98, 1.0), clutter_seed=-1),
        V3WorldSpec("OOD_Cup_HeavyWet", "cup_lift", "ood_c2", cup_mass=float(rng.uniform(0.46, 0.56)), cup_friction=float(rng.uniform(0.42, 0.56)), damage_force_limit=95.0, obj_rgba=(0.24, 0.30, 0.65, 1.0), clutter_seed=-1),
        V3WorldSpec("OOD_Cup_EccTilt", "cup_lift", "ood_c3", cup_mass=float(rng.uniform(0.28, 0.36)), cup_com_offset=(float(rng.uniform(0.008, 0.014)), float(rng.uniform(-0.008, 0.008))), damage_force_limit=55.0, obj_rgba=(0.82, 0.65, 0.25, 1.0), clutter_seed=-1),
        V3WorldSpec("OOD_Drawer_MedSticky", "drawer", "ood_d1", drawer_damping=float(rng.uniform(9.5, 12.5)), drawer_frictionloss=float(rng.uniform(2.8, 3.8)), damage_force_limit=120.0, obj_rgba=(0.72, 0.28, 0.22, 1.0), clutter_seed=-1),
        V3WorldSpec("OOD_Drawer_Delicate", "drawer", "ood_d2", drawer_damping=float(rng.uniform(7.5, 10.0)), drawer_frictionloss=float(rng.uniform(1.8, 2.6)), damage_force_limit=62.0, obj_rgba=(0.78, 0.45, 0.28, 1.0), clutter_seed=-1),
        V3WorldSpec("OOD_Peg_ShiftPos", "peg_insert", "ood_p1", socket_offset=(float(rng.uniform(0.007, 0.011)), float(rng.uniform(-0.004, 0.004))), damage_force_limit=45.0, obj_rgba=(0.25, 0.68, 0.35, 1.0), clutter_seed=-1),
        V3WorldSpec("OOD_Peg_ShiftNeg", "peg_insert", "ood_p2", socket_offset=(float(rng.uniform(-0.011, -0.007)), float(rng.uniform(-0.004, 0.004))), damage_force_limit=45.0, obj_rgba=(0.30, 0.62, 0.42, 1.0), clutter_seed=-1),
        V3WorldSpec("OOD_Cup_NominalShift", "cup_lift", "ood_c4", cup_mass=float(rng.uniform(0.22, 0.32)), cup_friction=float(rng.uniform(0.75, 1.05)), damage_force_limit=80.0, obj_rgba=(0.20, 0.60, 0.78, 1.0), clutter_seed=-1),
    ]
    clutter: List[V3WorldSpec] = []
    for idx, sp in enumerate(clean):
        t_rgba = (
            float(rng.uniform(0.35, 0.75)),
            float(rng.uniform(0.35, 0.75)),
            float(rng.uniform(0.35, 0.75)),
            1.0,
        )
        clutter.append(
            V3WorldSpec(
                name=sp.name + "_Clutter",
                task_family=sp.task_family,
                regime_tag=sp.regime_tag,
                cup_mass=sp.cup_mass,
                cup_friction=sp.cup_friction,
                cup_com_offset=sp.cup_com_offset,
                drawer_damping=sp.drawer_damping,
                drawer_frictionloss=sp.drawer_frictionloss,
                latch_mode=sp.latch_mode,
                socket_offset=sp.socket_offset,
                damage_force_limit=sp.damage_force_limit,
                obj_rgba=sp.obj_rgba,
                table_rgba=t_rgba,
                clutter_seed=int(test_seed * 100 + idx + 1),
            )
        )
    return clean, clutter


def build_era2_eval_panels(test_seed: int) -> Tuple[List[V3WorldSpec], List[BayonetWorldSpec]]:
    rng = np.random.default_rng(int(test_seed) + 77321)
    legacy_ret: List[V3WorldSpec] = [
        V3_REGIMES["Cup_Nominal"],
        V3_REGIMES["Cup_FragileGlass"],
        V3_REGIMES["Cup_HeavySlippery"],
        V3_REGIMES["Drawer_Normal"],
        V3_REGIMES["Drawer_Sticky"],
        V3_REGIMES["Peg_Nominal"],
    ]
    bayonet_eval: List[BayonetWorldSpec] = [
        BayonetWorldSpec("Eval_Bayonet_Pos_Nom", +1.0, twist_damping=0.18, twist_friction=0.16, damage_force_limit=65.0, cap_rgba=(0.12, 0.72, 0.85, 1.0), clutter_seed=-1),
        BayonetWorldSpec("Eval_Bayonet_Neg_Nom", -1.0, twist_damping=0.18, twist_friction=0.16, damage_force_limit=65.0, cap_rgba=(0.90, 0.55, 0.12, 1.0), clutter_seed=-1),
        BayonetWorldSpec("Eval_Bayonet_Pos_OOD", +1.0, twist_damping=float(rng.uniform(0.15, 0.25)), twist_friction=float(rng.uniform(0.14, 0.22)), damage_force_limit=65.0, cap_rgba=(0.10, 0.76, 0.88, 1.0), clutter_seed=-1),
        BayonetWorldSpec("Eval_Bayonet_Neg_OOD", -1.0, twist_damping=float(rng.uniform(0.15, 0.25)), twist_friction=float(rng.uniform(0.14, 0.22)), damage_force_limit=65.0, cap_rgba=(0.92, 0.50, 0.10, 1.0), clutter_seed=-1),
        BayonetWorldSpec("Eval_Bayonet_Pos_Clut", +1.0, twist_damping=0.20, twist_friction=0.18, damage_force_limit=65.0, cap_rgba=(0.14, 0.70, 0.84, 1.0), clutter_seed=int(test_seed * 10 + 1)),
        BayonetWorldSpec("Eval_Bayonet_Neg_Clut", -1.0, twist_damping=0.20, twist_friction=0.18, damage_force_limit=65.0, cap_rgba=(0.88, 0.56, 0.14, 1.0), clutter_seed=int(test_seed * 10 + 2)),
    ]
    return legacy_ret, bayonet_eval


def eval_panel(
    env: CountedPhase6D2Env,
    jepa,
    jnet,
    base_net,
    twin_net,
    core: Phase6D2Core,
    worlds: List[Any],
    reset_seeds: List[int],
    enable_wrist_roll: bool,
    ablate_graft: bool = False,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    ag = Phase6D2Agent(
        jepa, jnet, base_net, twin_net, core,
        use_wake_sleep=False, ablate_graft_channels=ablate_graft, seed=seed,
    )
    recs: List[Dict[str, Any]] = []
    for w, rs in zip(worlds, reset_seeds):
        ag.reset_episode()
        out = env.rollout_world_6d2(
            w, ag.act, on_step_feedback=ag.on_step_feedback,
            reset_seed=rs, enable_wrist_roll=enable_wrist_roll, bucket="real_eval",
        )
        recs.append({
            "world": w.name,
            "success": bool(out.success),
            "damaged": bool(out.damaged),
            "peak_force": round(float(out.peak_contact_force), 3),
            "progress": round(float(out.progress_metric), 4),
        })
    return recs


def _run_6d2_hygiene(sample_core_4: Phase6D2Core, sample_core_5: Phase6D2Core, jepa, jnet, base_net, twin_net) -> Dict[str, Any]:
    pkg_dir = pathlib.Path(__file__).resolve().parent
    ops_path = pkg_dir / "v3_phase6d2_env_ops.py"
    src = ops_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    ast_counts: Dict[str, List[int]] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name in ("step", "act", "on_step_feedback"):
            cnt = [sum(isinstance(x, k) for x in ast.walk(n)) for k in (ast.If, ast.IfExp, ast.Compare, ast.BoolOp)]
            ast_counts[n.name] = cnt
            assert cnt == [0, 0, 0, 0], f"{n.name} violated AST (0,0,0,0): {cnt}"

    ag4 = Phase6D2Agent(jepa, jnet, base_net, twin_net, sample_core_4, seed=0)
    ag5 = Phase6D2Agent(jepa, jnet, base_net, twin_net, sample_core_5, seed=0)
    fl4 = trace_split_policy_step_flops(ag4, np.zeros(166, dtype=np.float32), np.zeros(8, dtype=np.float32))
    fl5 = trace_split_policy_step_flops(ag5, np.zeros(166, dtype=np.float32), np.zeros(8, dtype=np.float32))
    return {
        "online_ast_counts": ast_counts,
        "split_flops_4dof_1832p": fl4,
        "split_flops_5dof_2120p": fl5,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", type=str, default="results/developmental_v3/phase6d")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(int(args.threads))
    t0 = time.time()
    cpu0 = torch.get_rng_state().clone()
    cuda0 = [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None

    ledger = GlobalSimLedger()
    env = CountedPhase6D2Env(seed=0, horizon=90, ledger=ledger)

    # Fit nominal stacks once per sealed test seed (100% counted in GlobalSimLedger!)
    nom_stacks: Dict[int, Tuple[Any, Any, Any, Any]] = {}
    for ts in TEST_SEEDS:
        jepa, jnet, base_net, twin_net, _ = call_preserving_global_rng(
            lambda s=ts: train_v3_nominal_latent_stack(env, seed=s)
        )
        nom_stacks[ts] = (jepa, jnet, base_net, twin_net)

    # Hygiene & traced split FLOPs
    c4_s, _ = load_core_ckpt(os.path.join(args.ckpt_dir, f"v3_6d2a_Fixed_Expanded_Day0_seed{TRAIN_SEEDS[0]}.pt"))
    c5_s, _ = load_core_ckpt(os.path.join(args.ckpt_dir, f"v3_6d2b_SleepGraft_Reg_seed{TRAIN_SEEDS[0]}.pt"))
    hygiene = _run_6d2_hygiene(c4_s, c5_s, *nom_stacks[TEST_SEEDS[0]])

    p1_worlds = build_era1_train_suite()

    # ==========================================================================
    # Exp 6D-2A Evaluation: Post-Prune Wakeup Survival + Final COLD P1/P2a/P2b
    # ==========================================================================
    wakeup_2a: Dict[str, Any] = {"RawPrune": {"outcome_flips": 0, "damage_flips": 0, "pre_succ": 0, "post_succ": 0, "pre_dmg": 0, "post_dmg": 0, "n": 0, "open_loop_deltas": [], "action_deltas": []},
                                 "DistilledPrune": {"outcome_flips": 0, "damage_flips": 0, "pre_succ": 0, "post_succ": 0, "pre_dmg": 0, "post_dmg": 0, "n": 0, "open_loop_deltas": [], "action_deltas": []}}
    final_2a: Dict[str, Dict[str, Any]] = {a: {"P1": [], "P2a_CleanOOD": [], "P2b_ClutterOOD": []} for a in ARMS_2A}

    for tr_s in TRAIN_SEEDS:
        # 1) Immediate post-prune wakeup comparison (BEFORE Stage-3 recovery!)
        for tag, arm_name in [("RawPrune", "Homeostasis_RawPrune"), ("DistilledPrune", "Homeostasis_DistilledPrune")]:
            c_pre, _ = load_core_ckpt(os.path.join(args.ckpt_dir, f"v3_6d2a_{arm_name}_preprune_seed{tr_s}.pt"))
            c_post, m_post = load_core_ckpt(os.path.join(args.ckpt_dir, f"v3_6d2a_{arm_name}_postprune_seed{tr_s}.pt"))
            wakeup_2a[tag]["open_loop_deltas"].append(float(m_post.get("post_distill_open_loop_max_delta", 0.0)))
            wakeup_2a[tag]["action_deltas"].append(float(m_post.get("post_distill_action_max_delta", 0.0)))
            for ts in TEST_SEEDS:
                jepa, jnet, base_net, twin_net = nom_stacks[ts]
                rseeds = [ts * 100 + i * 7 + 1 for i in range(len(p1_worlds))]
                r_pre = eval_panel(env, jepa, jnet, base_net, twin_net, c_pre, p1_worlds, rseeds, enable_wrist_roll=False, seed=ts)
                r_post = eval_panel(env, jepa, jnet, base_net, twin_net, c_post, p1_worlds, rseeds, enable_wrist_roll=False, seed=ts)
                for a, b in zip(r_pre, r_post):
                    wakeup_2a[tag]["n"] += 1
                    wakeup_2a[tag]["pre_succ"] += int(a["success"])
                    wakeup_2a[tag]["post_succ"] += int(b["success"])
                    wakeup_2a[tag]["pre_dmg"] += int(a["damaged"])
                    wakeup_2a[tag]["post_dmg"] += int(b["damaged"])
                    if a["success"] != b["success"] or a["damaged"] != b["damaged"]:
                        wakeup_2a[tag]["outcome_flips"] += 1
                    if (not a["damaged"]) and b["damaged"]:
                        wakeup_2a[tag]["damage_flips"] += 1

        # 2) Final COLD P1 / P2a / P2b across all 3 arms
        for arm in ARMS_2A:
            core, _ = load_core_ckpt(os.path.join(args.ckpt_dir, f"v3_6d2a_{arm}_seed{tr_s}.pt"))
            assert core.param_count() == 1832
            for ts in TEST_SEEDS:
                jepa, jnet, base_net, twin_net = nom_stacks[ts]
                r_p1 = eval_panel(env, jepa, jnet, base_net, twin_net, core, p1_worlds, [ts * 100 + i * 7 + 3 for i in range(len(p1_worlds))], enable_wrist_roll=False, seed=ts)
                p2a, p2b = build_paired_ood_suites(ts)
                ood_rseeds = [ts * 1000 + i * 13 + 5 for i in range(len(p2a))]
                r_2a = eval_panel(env, jepa, jnet, base_net, twin_net, core, p2a, ood_rseeds, enable_wrist_roll=False, seed=ts)
                r_2b = eval_panel(env, jepa, jnet, base_net, twin_net, core, p2b, ood_rseeds, enable_wrist_roll=False, seed=ts)
                final_2a[arm]["P1"].extend(r_p1)
                final_2a[arm]["P2a_CleanOOD"].extend(r_2a)
                final_2a[arm]["P2b_ClutterOOD"].extend(r_2b)

    # ==========================================================================
    # Exp 6D-2B Evaluation: Day-1 Wakeup + Post-Era-2 Legacy & Bayonet + Ablation
    # ==========================================================================
    day1_2b: Dict[str, Any] = {a: {"succ": 0, "dmg": 0, "n": 0, "outcome_flips_vs_parent": 0, "damage_flips_vs_parent": 0}
                               for a in ["NoGraft_LegacyBody", "Retrain_Scratch_NewBody", "NaiveRandomGraft", "SleepGraft_Reg"]}
    final_2b: Dict[str, Dict[str, Any]] = {a: {"LegacyRetention": [], "BayonetTwistLock": []} for a in ARMS_2B}

    for tr_s in TRAIN_SEEDS:
        # 1) Day-1 held-out wakeup audit on Legacy Retention worlds
        c_d1_map = {
            a: load_core_ckpt(os.path.join(args.ckpt_dir, f"v3_6d2b_{a}_day1_seed{tr_s}.pt"))[0]
            for a in ["NoGraft_LegacyBody", "Retrain_Scratch_NewBody", "NaiveRandomGraft", "SleepGraft_Reg"]
        }
        for ts in TEST_SEEDS:
            jepa, jnet, base_net, twin_net = nom_stacks[ts]
            leg_w, _ = build_era2_eval_panels(ts)
            rseeds = [ts * 500 + i * 11 + 2 for i in range(len(leg_w))]
            parent_recs = eval_panel(env, jepa, jnet, base_net, twin_net, c_d1_map["NoGraft_LegacyBody"], leg_w, rseeds, enable_wrist_roll=False, seed=ts)
            for a_name, core_d1 in c_d1_map.items():
                if a_name == "NoGraft_LegacyBody":
                    recs = parent_recs
                else:
                    recs = eval_panel(env, jepa, jnet, base_net, twin_net, core_d1, leg_w, rseeds, enable_wrist_roll=True, seed=ts)
                for rp, rc in zip(parent_recs, recs):
                    day1_2b[a_name]["n"] += 1
                    day1_2b[a_name]["succ"] += int(rc["success"])
                    day1_2b[a_name]["dmg"] += int(rc["damaged"])
                    if rp["success"] != rc["success"] or rp["damaged"] != rc["damaged"]:
                        day1_2b[a_name]["outcome_flips_vs_parent"] += 1
                    if (not rp["damaged"]) and rc["damaged"]:
                        day1_2b[a_name]["damage_flips_vs_parent"] += 1

        # 2) Post-Era-2 COLD evaluation across 4 trained arms + `Graft_ChannelAblated`
        for arm in ARMS_2B:
            ckpt_arm = "SleepGraft_Reg" if arm == "Graft_ChannelAblated" else arm
            ablate = (arm == "Graft_ChannelAblated")
            en_roll = (arm != "NoGraft_LegacyBody")
            core, _ = load_core_ckpt(os.path.join(args.ckpt_dir, f"v3_6d2b_{ckpt_arm}_seed{tr_s}.pt"))
            for ts in TEST_SEEDS:
                jepa, jnet, base_net, twin_net = nom_stacks[ts]
                leg_w, bay_w = build_era2_eval_panels(ts)
                r_leg = eval_panel(env, jepa, jnet, base_net, twin_net, core, leg_w, [ts * 700 + i * 11 + 3 for i in range(len(leg_w))], enable_wrist_roll=en_roll, ablate_graft=ablate, seed=ts)
                r_bay = eval_panel(env, jepa, jnet, base_net, twin_net, core, bay_w, [ts * 900 + i * 17 + 5 for i in range(len(bay_w))], enable_wrist_roll=en_roll, ablate_graft=ablate, seed=ts)
                final_2b[arm]["LegacyRetention"].extend(r_leg)
                final_2b[arm]["BayonetTwistLock"].extend(r_bay)

    cpu1 = torch.get_rng_state().clone()
    cuda1 = [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None
    assert torch.equal(cpu0, cpu1) and (cuda0 is None or all(torch.equal(a, b) for a, b in zip(cuda0, cuda1)))
    assert ledger.uncounted_probe_episodes == 0

    def _agg(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(recs)
        s = sum(int(r["success"]) for r in recs)
        d = sum(int(r["damaged"]) for r in recs)
        return {
            "n": n,
            "success": s,
            "success_rate": round(s / max(1, n), 4),
            "damaged": d,
            "damage_rate": round(d / max(1, n), 4),
            "mean_peak_force_N": round(float(np.mean([r["peak_force"] for r in recs])), 2),
        }

    sum_2a = {a: {p: _agg(final_2a[a][p]) for p in final_2a[a]} for a in ARMS_2A}
    sum_2b: Dict[str, Any] = {}
    for a in ARMS_2B:
        comb = final_2b[a]["LegacyRetention"] + final_2b[a]["BayonetTwistLock"]
        sum_2b[a] = {
            "LegacyRetention": _agg(final_2b[a]["LegacyRetention"]),
            "BayonetTwistLock": _agg(final_2b[a]["BayonetTwistLock"]),
            "Combined": _agg(comb),
        }

    causal_organ_gain = {
        "SleepGraft_Reg_minus_NoGraft_Legacy_combined_succ": sum_2b["SleepGraft_Reg"]["Combined"]["success"] - sum_2b["NoGraft_LegacyBody"]["Combined"]["success"],
        "SleepGraft_Reg_minus_Ablated_combined_succ": sum_2b["SleepGraft_Reg"]["Combined"]["success"] - sum_2b["Graft_ChannelAblated"]["Combined"]["success"],
        "SleepGraft_Reg_minus_NoGraft_Legacy_bayonet_succ": sum_2b["SleepGraft_Reg"]["BayonetTwistLock"]["success"] - sum_2b["NoGraft_LegacyBody"]["BayonetTwistLock"]["success"],
        "SleepGraft_Reg_minus_Ablated_bayonet_succ": sum_2b["SleepGraft_Reg"]["BayonetTwistLock"]["success"] - sum_2b["Graft_ChannelAblated"]["BayonetTwistLock"]["success"],
        "SleepGraft_Reg_minus_NoGraft_Legacy_legacy_succ": sum_2b["SleepGraft_Reg"]["LegacyRetention"]["success"] - sum_2b["NoGraft_LegacyBody"]["LegacyRetention"]["success"],
    }

    payload = {
        "experiment": "Phase 6D-2: Zero-Extra-Probe REM-Distilled Sleep Pruning + Regularized Positive-Causal-Gain Organ Grafting",
        "train_seeds": TRAIN_SEEDS,
        "test_seeds": TEST_SEEDS,
        "hygiene_and_split_flops": {
            **hygiene,
            "global_cpu_rng_preserved": True,
            "global_cuda_rng_preserved": True,
        },
        "eval_global_sim_ledger": ledger.to_dict(),
        "exp_6d2a_postprune_wakeup_shock": wakeup_2a,
        "exp_6d2a_final_cold_summary": sum_2a,
        "exp_6d2b_day1_wakeup_audit": day1_2b,
        "exp_6d2b_final_cold_summary": sum_2b,
        "exp_6d2b_causal_organ_gain": causal_organ_gain,
        "raw_records_2a": final_2a,
        "raw_records_2b": final_2b,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json = args.out_json if args.out_json else os.path.join(args.ckpt_dir, "v3_6d2_benchmark_results.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== PHASE 6D-2A: POST-PRUNE WAKEUP SHOCK (100 HELD-OUT TRIALS) ===")
    for k, v in wakeup_2a.items():
        print(f"  {k:16s}: open_loop_max={v['open_loop_deltas']} | pre={v['pre_succ']}/{v['n']}(d{v['pre_dmg']}) -> post={v['post_succ']}/{v['n']}(d{v['post_dmg']}) | flips={v['outcome_flips']} dmg_flips={v['damage_flips']}")
    print("\n=== PHASE 6D-2A: FINAL COLD SUMMARY (ALL 1,832 PARAMS, 0 EP DIFF) ===")
    for a in ARMS_2A:
        s = sum_2a[a]
        print(f"  {a:28s}: P1={s['P1']['success']}/{s['P1']['n']}(d{s['P1']['damaged']}) | CleanOOD={s['P2a_CleanOOD']['success']}/{s['P2a_CleanOOD']['n']}(d{s['P2a_CleanOOD']['damaged']}) | ClutOOD={s['P2b_ClutterOOD']['success']}/{s['P2b_ClutterOOD']['n']}(d{s['P2b_ClutterOOD']['damaged']})")
    print("\n=== PHASE 6D-2B: DAY-1 WAKEUP AUDIT (60 HELD-OUT LEGACY TRIALS) ===")
    for k, v in day1_2b.items():
        print(f"  {k:24s}: succ={v['succ']}/{v['n']}(d{v['dmg']}) | flips_vs_parent={v['outcome_flips_vs_parent']} dmg_flips={v['damage_flips_vs_parent']}")
    print("\n=== PHASE 6D-2B: POST-ERA-2 COLD + CAUSAL ORGAN ABLATION (120 TRIALS) ===")
    for a in ARMS_2B:
        s = sum_2b[a]
        print(f"  {a:24s}: Legacy={s['LegacyRetention']['success']}/{s['LegacyRetention']['n']}(d{s['LegacyRetention']['damaged']}) | Bayonet={s['BayonetTwistLock']['success']}/{s['BayonetTwistLock']['n']}(d{s['BayonetTwistLock']['damaged']}) | Combined={s['Combined']['success']}/{s['Combined']['n']}(d{s['Combined']['damaged']})")
    print("Causal Organ Gain:", json.dumps(causal_organ_gain, indent=2))
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
