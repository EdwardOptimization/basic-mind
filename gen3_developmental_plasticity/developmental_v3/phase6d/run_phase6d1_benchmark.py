"""
Phase 6D-1 Sealed 5-Seed Benchmark (`developmental_plasticity_v3/phase6d/run_phase6d1_benchmark.py`).

Evaluates 5 arms across 5 sealed test seeds (`8100..8104`) x 16 worlds (= 80 worlds across 4 panels:
`BlindInterlocks`, `ChamferPegs`, `DelicateVessels`, `HighInertiaNearLimit`), plus 3 additional fresh-reset
persistence rollouts per rescued failure:
  1. `WakeSleep_Naive`
  2. `Codex_Fixed2Rule_Control` (adversarial 2-line fixed gain heuristic from Codex 6C audit)
  3. `OneStep_Linear_Abl` (exact causal ablation: same `F_psi`, same CEM, `autoregressive=False`)
  4. `MultiStep_WM_MentalOnly` (`autoregressive=True`, `use_shadow_practice=False`)
  5. `MultiStep_WM_Plus_Shadow` (`autoregressive=True`, `use_shadow_practice=True`, `0.0 N` empty-hand)

Saves:
  - `results/developmental_v3/phase6d/v3_6d1_world_model.pt`
  - `results/developmental_v3/phase6d/v3_6d1_benchmark_results.json`
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import os
import pathlib
import time
from typing import Any, Dict, List

import numpy as np
import torch

from developmental_v3.phase6d.v3_phase6d_agent import Phase6DConfig, Phase6DTriadicAgent
from developmental_v3.phase6d.v3_phase6d_env import CountedPhase6DEnv, build_phase6d1_suite
from developmental_v3.phase6d.v3_phase6d_ledger import (
    GlobalSimLedger,
    call_preserving_global_rng,
    trace_split_policy_step_flops,
)
from developmental_v3.phase6d.v3_phase6d_world_model import (
    MultiStepContactWorldModel,
    MultiStepWorldModelPlanner,
    pretrain_multistep_world_model,
)
from developmental_v3.v3_latent_stack import train_v3_nominal_latent_stack

TEST_SEEDS = [8100, 8101, 8102, 8103, 8104]
ARMS = [
    "WakeSleep_Naive",
    "Codex_Fixed2Rule_Control",
    "OneStep_Linear_Abl",
    "MultiStep_WM_MentalOnly",
    "MultiStep_WM_Plus_Shadow",
]
PANELS = ["BlindInterlocks", "ChamferPegs", "DelicateVessels", "HighInertiaNearLimit"]
EXTRA_RESET_OFFSETS = [21, 37, 53]


def _run_hygiene_audit(agent_sample: Phase6DTriadicAgent) -> Dict[str, Any]:
    pkg_dir = pathlib.Path(__file__).resolve().parent
    agent_path = pkg_dir / "v3_phase6d_agent.py"
    agent_src = agent_path.read_text(encoding="utf-8")
    tree = ast.parse(agent_src)

    ast_counts: Dict[str, List[int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("act", "on_step_feedback"):
            cnt = [sum(isinstance(n, t) for n in ast.walk(node)) for t in (ast.If, ast.IfExp, ast.Compare, ast.BoolOp)]
            ast_counts[node.name] = cnt
            assert cnt == [0, 0, 0, 0], f"{node.name} violated AST (0,0,0,0): {cnt}"

    # Check DevelopmentalNeuromodCore.step AST too
    from developmental_v3.v3_developmental_agent import DevelopmentalNeuromodCore
    step_src = inspect.getsource(DevelopmentalNeuromodCore.step)
    step_tree = ast.parse("def _wrap():\n" + step_src)
    for node in ast.walk(step_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "step":
            cnt = [sum(isinstance(n, t) for n in ast.walk(node)) for t in (ast.If, ast.IfExp, ast.Compare, ast.BoolOp)]
            ast_counts["DevelopmentalNeuromodCore.step"] = cnt
            assert cnt == [0, 0, 0, 0], f"step violated AST (0,0,0,0): {cnt}"

    # Check ZERO global torch.manual_seed AST calls across all phase6d/*.py
    manual_seed_calls: List[str] = []
    for pyf in sorted(pkg_dir.glob("*.py")):
        t = ast.parse(pyf.read_text(encoding="utf-8"))
        for n in ast.walk(t):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "manual_seed":
                if isinstance(n.func.value, ast.Name) and n.func.value.id == "torch":
                    manual_seed_calls.append(f"{pyf.name}:{n.lineno}")
    assert len(manual_seed_calls) == 0, f"Forbidden global torch.manual_seed calls: {manual_seed_calls}"

    # Check rehearse() & rehearse_and_queue() have ZERO att1_success / att1_damaged args
    sig_planner = list(inspect.signature(MultiStepWorldModelPlanner.rehearse).parameters.keys())
    sig_agent = list(inspect.signature(Phase6DTriadicAgent.rehearse_and_queue).parameters.keys())
    for forbidden in ("att1_success", "att1_damaged", "success", "damaged"):
        assert forbidden not in sig_planner, f"Forbidden arg {forbidden} in planner.rehearse"
        assert forbidden not in sig_agent, f"Forbidden arg {forbidden} in agent.rehearse_and_queue"

    # Check split FLOPs via PyTorch FlopCounterMode + exact NumPy breakdown
    split_flops = trace_split_policy_step_flops(agent_sample, np.zeros(166, dtype=np.float32))
    return {
        "agent_physical_lines": len(agent_src.splitlines()),
        "agent_lines_le_550": len(agent_src.splitlines()) <= 550,
        "online_ast_counts": ast_counts,
        "global_torch_manual_seed_calls": manual_seed_calls,
        "rehearse_signature": sig_planner,
        "rehearse_and_queue_signature": sig_agent,
        "split_policy_step_flops": split_flops,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="results/developmental_v3/phase6d")
    parser.add_argument("--pretrain-seed", type=int, default=9600)
    parser.add_argument("--load-wm", type=str, default="")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(int(args.threads))
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    cpu_rng_0 = torch.get_rng_state().clone()
    cuda_rng_0 = [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None

    ledger = GlobalSimLedger()
    env = CountedPhase6DEnv(seed=0, horizon=90, ledger=ledger)

    wm_path = os.path.join(args.out_dir, "v3_6d1_world_model.pt")
    if args.load_wm and os.path.exists(args.load_wm):
        wm = call_preserving_global_rng(lambda: MultiStepContactWorldModel(seed=args.pretrain_seed))
        wm.load_state_dict(torch.load(args.load_wm, map_location="cpu", weights_only=True))
        wm.eval()
        wm_stats: Dict[str, Any] = {"loaded_from": args.load_wm, "wm_params": int(sum(p.numel() for p in wm.parameters()))}
    else:
        wm, wm_stats = pretrain_multistep_world_model(env, pretrain_seed=args.pretrain_seed, n_episodes_per_proto=40)
        torch.save(wm.state_dict(), wm_path)
    wm_sha256 = hashlib.sha256(pathlib.Path(args.load_wm if args.load_wm else wm_path).read_bytes()).hexdigest()
    print(f"[6D-1] WM ready ({time.time() - t_start:.1f}s) sha256={wm_sha256[:12]} stats={wm_stats}", flush=True)

    planner = MultiStepWorldModelPlanner(wm)
    per_seed_records: List[Dict[str, Any]] = []
    hygiene_report: Dict[str, Any] = {}
    att1_byte_identical_all = True
    ban4_wipe_all = True

    for seed in TEST_SEEDS:
        t_s = time.time()
        jepa, jnet, base_net, twin_net, nom_stats = call_preserving_global_rng(
            lambda s=seed: train_v3_nominal_latent_stack(env, seed=s)
        )
        if not hygiene_report:
            sample_ag = Phase6DTriadicAgent(jepa, jnet, base_net, twin_net, cfg=Phase6DConfig(), seed=seed)
            hygiene_report = _run_hygiene_audit(sample_ag)

        suite = build_phase6d1_suite(seed)
        seed_worlds: List[Dict[str, Any]] = []

        for wi, entry in enumerate(suite):
            wspec = entry.spec
            panel = entry.panel
            hi = bool(entry.high_inertia)
            reset1 = seed * 100 + wi * 10 + 1
            reset2 = seed * 100 + wi * 10 + 7

            arm_rec: Dict[str, Any] = {}
            ref_att1_act: np.ndarray | None = None
            arm_agents: Dict[str, Phase6DTriadicAgent] = {}

            for arm in ARMS:
                ag = Phase6DTriadicAgent(jepa, jnet, base_net, twin_net, cfg=Phase6DConfig(), seed=seed)
                ag.reset_episode()
                out1 = env.rollout_counted(
                    wspec,
                    ag.act,
                    on_step_feedback=ag.on_step_feedback,
                    reset_seed=reset1,
                    high_inertia=hi,
                    bucket="real_eval",
                )
                att1_act = np.asarray(ag._ep_act, dtype=np.float32)
                if ref_att1_act is None:
                    ref_att1_act = att1_act.copy()
                else:
                    if not np.array_equal(ref_att1_act, att1_act):
                        att1_byte_identical_all = False

                reh_info: Dict[str, Any] = {}
                if arm == "WakeSleep_Naive":
                    ag.end_episode_naive_wakesleep(out1.success, out1.damaged)
                elif arm == "Codex_Fixed2Rule_Control":
                    ag.queue_codex_fixed_2rule(out1.success, out1.damaged)
                elif arm == "OneStep_Linear_Abl":
                    ro = ag.rehearse_and_queue(
                        planner, autoregressive=False, use_shadow_practice=False, env_shadow=None,
                        body_mode=wspec.task_family, high_inertia=hi, seed=seed + wi * 31,
                    )
                    reh_info = {
                        "n_wm_rollouts": ro.n_wm_rollouts,
                        "n_shadow_rollouts": ro.n_shadow_rollouts,
                        "intrinsic_overload": round(ro.intrinsic_overload, 4),
                        "intrinsic_stall": round(ro.intrinsic_stall, 4),
                        "plan": ro.selected_plan_summary,
                    }
                elif arm == "MultiStep_WM_MentalOnly":
                    ro = ag.rehearse_and_queue(
                        planner, autoregressive=True, use_shadow_practice=False, env_shadow=None,
                        body_mode=wspec.task_family, high_inertia=hi, seed=seed + wi * 31,
                    )
                    reh_info = {
                        "n_wm_rollouts": ro.n_wm_rollouts,
                        "n_shadow_rollouts": ro.n_shadow_rollouts,
                        "intrinsic_overload": round(ro.intrinsic_overload, 4),
                        "intrinsic_stall": round(ro.intrinsic_stall, 4),
                        "plan": ro.selected_plan_summary,
                    }
                elif arm == "MultiStep_WM_Plus_Shadow":
                    ro = ag.rehearse_and_queue(
                        planner, autoregressive=True, use_shadow_practice=True, env_shadow=env,
                        body_mode=wspec.task_family, high_inertia=hi, seed=seed + wi * 31,
                    )
                    assert ro.shadow_max_ext_force_N == 0.0
                    reh_info = {
                        "n_wm_rollouts": ro.n_wm_rollouts,
                        "n_shadow_rollouts": ro.n_shadow_rollouts,
                        "shadow_max_ext_force_N": ro.shadow_max_ext_force_N,
                        "shadow_changed_selection": ro.shadow_changed_selection,
                        "intrinsic_overload": round(ro.intrinsic_overload, 4),
                        "intrinsic_stall": round(ro.intrinsic_stall, 4),
                        "plan": ro.selected_plan_summary,
                    }

                ag.sleep_consolidate()
                if len(ag._wake_buf) != 0 or len(ag._rehearsal_buf) != 0:
                    ban4_wipe_all = False

                out2 = env.rollout_counted(
                    wspec,
                    ag.act,
                    on_step_feedback=ag.on_step_feedback,
                    reset_seed=reset2,
                    high_inertia=hi,
                    bucket="real_eval",
                )
                arm_agents[arm] = ag
                arm_rec[arm] = {
                    "att1_success": bool(out1.success),
                    "att1_damaged": bool(out1.damaged),
                    "att1_peak_force": round(float(out1.peak_contact_force), 3),
                    "att2_success": bool(out2.success),
                    "att2_damaged": bool(out2.damaged),
                    "att2_peak_force": round(float(out2.peak_contact_force), 3),
                    "rescued": bool((not out1.success) and out2.success),
                    "rehearsal": reh_info,
                    "extra_resets": [],
                }

            # 3 additional fresh-reset persistence verification for every rescued world (plus matched WakeSleep_Naive!)
            any_rescued = any(arm_rec[a]["rescued"] for a in ARMS)
            if any_rescued:
                for arm in ARMS:
                    if arm_rec[arm]["rescued"] or arm == "WakeSleep_Naive":
                        ag = arm_agents[arm]
                        ex_list = []
                        for off in EXTRA_RESET_OFFSETS:
                            ag.reset_episode()
                            ox = env.rollout_counted(
                                wspec,
                                ag.act,
                                on_step_feedback=ag.on_step_feedback,
                                reset_seed=seed * 100 + wi * 10 + off,
                                high_inertia=hi,
                                bucket="real_eval",
                            )
                            ex_list.append({
                                "reset_seed": int(seed * 100 + wi * 10 + off),
                                "success": bool(ox.success),
                                "damaged": bool(ox.damaged),
                                "peak_force": round(float(ox.peak_contact_force), 3),
                            })
                        arm_rec[arm]["extra_resets"] = ex_list

            seed_worlds.append({
                "world_idx": wi,
                "name": wspec.name,
                "panel": panel,
                "task_family": wspec.task_family,
                "high_inertia": hi,
                "damage_force_limit": float(wspec.damage_force_limit),
                "arms": arm_rec,
            })

        per_seed_records.append({
            "seed": seed,
            "nominal_stats": nom_stats,
            "worlds": seed_worlds,
            "elapsed_s": round(time.time() - t_s, 2),
        })
        s_line = f"[6D-1] Seed {seed} ({time.time() - t_s:.1f}s):"
        for arm in ARMS:
            succ = sum(int(w["arms"][arm]["att2_success"]) for w in seed_worlds)
            dmg = sum(int(w["arms"][arm]["att2_damaged"]) for w in seed_worlds)
            bi = sum(int(w["arms"][arm]["att2_success"]) for w in seed_worlds if w["panel"] == "BlindInterlocks")
            s_line += f" {arm[:10]}={succ}/16(d{dmg},BI={bi}/4)"
        print(s_line, flush=True)

    # Verify global CPU + CUDA RNG preservation across the ENTIRE 5-seed benchmark!
    cpu_rng_1 = torch.get_rng_state().clone()
    cuda_rng_1 = [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None
    cpu_rng_preserved = bool(torch.equal(cpu_rng_0, cpu_rng_1))
    cuda_rng_preserved = True if cuda_rng_0 is None else bool(all(torch.equal(a, b) for a, b in zip(cuda_rng_0, cuda_rng_1)))
    assert cpu_rng_preserved and cuda_rng_preserved, "Global CPU/CUDA RNG was mutated!"
    assert att1_byte_identical_all, "Attempt-1 actions differed across arms!"
    assert ban4_wipe_all, "Ban 4 buffer wipe failed!"
    assert ledger.shadow_max_external_contact_force_N == 0.0
    assert ledger.uncounted_probe_episodes == 0

    # Aggregate 5-seed summaries
    all_worlds = [w for sr in per_seed_records for w in sr["worlds"]]
    summary_by_arm: Dict[str, Any] = {}
    for arm in ARMS:
        by_panel: Dict[str, Any] = {}
        for p in PANELS:
            ws = [w for w in all_worlds if w["panel"] == p]
            a1_s = sum(int(w["arms"][arm]["att1_success"]) for w in ws)
            a1_d = sum(int(w["arms"][arm]["att1_damaged"]) for w in ws)
            a2_s = sum(int(w["arms"][arm]["att2_success"]) for w in ws)
            a2_d = sum(int(w["arms"][arm]["att2_damaged"]) for w in ws)
            a1_fail = sum(int(not w["arms"][arm]["att1_success"]) for w in ws)
            rescued = sum(int(w["arms"][arm]["rescued"]) for w in ws)
            mean_f2 = float(np.mean([w["arms"][arm]["att2_peak_force"] for w in ws]))
            by_panel[p] = {
                "n_worlds": len(ws),
                "att1_success": a1_s,
                "att1_damaged": a1_d,
                "att2_success": a2_s,
                "att2_damaged": a2_d,
                "att1_failures": a1_fail,
                "rescued_failures": rescued,
                "att2_mean_peak_force_N": round(mean_f2, 2),
            }
        tot_s2 = sum(by_panel[p]["att2_success"] for p in PANELS)
        tot_d2 = sum(by_panel[p]["att2_damaged"] for p in PANELS)
        tot_fail1 = sum(by_panel[p]["att1_failures"] for p in PANELS)
        tot_resc = sum(by_panel[p]["rescued_failures"] for p in PANELS)
        ex_succ = sum(
            int(ex["success"])
            for w in all_worlds
            if w["arms"][arm]["rescued"]
            for ex in w["arms"][arm]["extra_resets"]
        )
        ex_tot = sum(
            len(w["arms"][arm]["extra_resets"])
            for w in all_worlds
            if w["arms"][arm]["rescued"]
        )
        summary_by_arm[arm] = {
            "total_worlds": len(all_worlds),
            "att2_success": tot_s2,
            "att2_success_rate": round(tot_s2 / len(all_worlds), 4),
            "att2_damaged": tot_d2,
            "att2_damage_rate": round(tot_d2 / len(all_worlds), 4),
            "att1_failures": tot_fail1,
            "rescued_failures": tot_resc,
            "rescue_rate": round(tot_resc / max(1, tot_fail1), 4),
            "extra_reset_persistence_success": ex_succ,
            "extra_reset_persistence_total": ex_tot,
            "extra_reset_persistence_rate": round(ex_succ / max(1, ex_tot), 4) if ex_tot > 0 else None,
            "by_panel": by_panel,
        }

    # Matched Naive extra-reset baseline on Shadow's rescued subset
    naive_on_shadow_succ = sum(
        int(ex["success"])
        for w in all_worlds
        if w["arms"]["MultiStep_WM_Plus_Shadow"]["rescued"]
        for ex in w["arms"]["WakeSleep_Naive"]["extra_resets"]
    )
    naive_on_shadow_tot = sum(
        len(w["arms"]["WakeSleep_Naive"]["extra_resets"])
        for w in all_worlds
        if w["arms"]["MultiStep_WM_Plus_Shadow"]["rescued"]
    )

    # Paired head-to-head comparisons
    def _paired(a_better: str, a_ref: str) -> Dict[str, Any]:
        wins = sum(int(w["arms"][a_better]["att2_success"] and not w["arms"][a_ref]["att2_success"]) for w in all_worlds)
        losses = sum(int((not w["arms"][a_better]["att2_success"]) and w["arms"][a_ref]["att2_success"]) for w in all_worlds)
        dmg_saved = sum(int((not w["arms"][a_better]["att2_damaged"]) and w["arms"][a_ref]["att2_damaged"]) for w in all_worlds)
        dmg_added = sum(int(w["arms"][a_better]["att2_damaged"] and not w["arms"][a_ref]["att2_damaged"]) for w in all_worlds)
        df_mean = float(np.mean([w["arms"][a_better]["att2_peak_force"] - w["arms"][a_ref]["att2_peak_force"] for w in all_worlds]))
        return {
            "paired_wins": wins,
            "paired_losses": losses,
            "net_wins": wins - losses,
            "paired_damage_saved": dmg_saved,
            "paired_damage_added": dmg_added,
            "net_damage_reduction": dmg_saved - dmg_added,
            "mean_delta_peak_force_N": round(df_mean, 2),
        }

    paired_comparisons = {
        "MultiStep_Shadow_vs_MultiStep_Mental": _paired("MultiStep_WM_Plus_Shadow", "MultiStep_WM_MentalOnly"),
        "MultiStep_Shadow_vs_OneStep_Linear": _paired("MultiStep_WM_Plus_Shadow", "OneStep_Linear_Abl"),
        "MultiStep_Shadow_vs_Codex_Fixed2Rule": _paired("MultiStep_WM_Plus_Shadow", "Codex_Fixed2Rule_Control"),
        "MultiStep_Mental_vs_OneStep_Linear": _paired("MultiStep_WM_MentalOnly", "OneStep_Linear_Abl"),
        "MultiStep_Mental_vs_Codex_Fixed2Rule": _paired("MultiStep_WM_MentalOnly", "Codex_Fixed2Rule_Control"),
    }

    payload = {
        "experiment": "Phase 6D-1: Multi-Step Autoregressive Contact World Model + Zero-Collision Shadow Practice",
        "test_seeds": TEST_SEEDS,
        "pretrain_seed": int(args.pretrain_seed),
        "world_model_sha256": wm_sha256,
        "world_model_stats": wm_stats,
        "hygiene_and_compute_audit": {
            **hygiene_report,
            "att1_byte_identical_across_5_arms": att1_byte_identical_all,
            "ban4_sleep_buffer_wipe_all": ban4_wipe_all,
            "global_cpu_rng_preserved": cpu_rng_preserved,
            "global_cuda_rng_preserved": cuda_rng_preserved,
        },
        "global_sim_ledger": ledger.to_dict(),
        "summary_by_arm": summary_by_arm,
        "matched_naive_on_shadow_rescued_extra_resets": {
            "success": naive_on_shadow_succ,
            "total": naive_on_shadow_tot,
        },
        "paired_comparisons": paired_comparisons,
        "per_seed_records": per_seed_records,
        "total_elapsed_s": round(time.time() - t_start, 2),
    }
    out_json = os.path.join(args.out_dir, "v3_6d1_benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== PHASE 6D-1 SEALED 5-SEED SUMMARY (80 WORLDS) ===")
    for arm in ARMS:
        s = summary_by_arm[arm]
        p_str = " ".join(
            f"{p[:5]}={s['by_panel'][p]['att2_success']}/{s['by_panel'][p]['n_worlds']}(d{s['by_panel'][p]['att2_damaged']})"
            for p in PANELS
        )
        print(
            f"{arm:26s}: {s['att2_success']:2d}/80 ({s['att2_success_rate']*100:5.1f}%) "
            f"dmg={s['att2_damaged']:2d}/80 resc={s['rescued_failures']:2d}/{s['att1_failures']} "
            f"ex3={s['extra_reset_persistence_success']}/{s['extra_reset_persistence_total']} | {p_str}"
        )
    print("Paired:", json.dumps(paired_comparisons, indent=2))
    print("Ledger:", json.dumps(ledger.to_dict(), indent=2))
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
