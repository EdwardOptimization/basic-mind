"""
Phase 7C-bis Full 6-Arm 5-Seed Benchmark, Same-Recipient Single-Factor Day-1 Audit,
P4b Dual Sensory Freeze & Bit-Exact `--load-models` Replay
(`native_embodied_brain_v4/phase7c_bis/run_phase7cbis_benchmark.py`).

Enforces every Phase 7C-bis remediation contract:
  - Suite C Attempt 1 runs EACH arm's OWN `agent.act(obs)` online controller (ZERO external probe!).
  - Suite C Attempt 2 & every Extra-3 Persistence trial resamples a FRESH multi-object layout
    (`env.resample_layout_handle`)!
  - `V4_Flat_NoSlowCortex_Abl` and `V4_Unconstrained_NoInnate_Abl` BOTH run FULL Ban-8b
    pessimistic closed-loop dreaming + 60-step `0.0 N` Empty-Hand Shadow on Suite C!
  - Same-recipient 4-way single-factor Day-1 counterfactual table (`ungrown`, `conserved_zero_residual`,
    `bridge_only_unconstrained`, `full_unconstrained`) saved in `weights_only=True` checkpoint and
    replayed bit-for-bit!
  - Transparent matched-common-success persistence comparison (`Full` vs `PriorOnly`) and `"N/A"`
    formatting for `0/0` rates!
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from native_embodied_brain_v4.phase7c_bis.v4_7cbis_arena_env import (
    CountedMultiObjArenaEnv7CBis,
    OpaqueWorldHandle,
    build_infant_single_handles,
    build_suite_a_handles,
    build_suite_b_handles,
    build_suite_c_handles,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_brain_agent import NativeBrainV4_7CBisAgent
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_dream_planner import (
    Ban8bPessimisticDreamPlanner7CBis,
    make_open_loop_spline_policy,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_ledger import (
    GlobalSimLedger,
    fmt_ratio_pct,
    trace_split_policy_step_flops,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_trainer import (
    Phase7CBisTrainedSuite,
    train_all_phase7cbis_arms_symmetric,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vision_wm import (
    AmortizedBlindPriorNet,
    LearnedTrajectoryContextGRU,
    PessimisticEnsembleWM,
    SpatialVision24x24Encoder,
)
from native_embodied_brain_v4.phase7c_bis.v4_7cbis_vla_baseline import StaticActionChunkVLA7CBis

DEFAULT_OUT_DIR = Path("results/native_embodied_brain_v4/phase7c_bis")
DEFAULT_CKPT_PATH = DEFAULT_OUT_DIR / "v4_7cbis_models.pt"
DEFAULT_JSON_PATH = DEFAULT_OUT_DIR / "v4_7cbis_benchmark_results.json"
EVAL_SEEDS = (8100, 8101, 8102, 8103, 8104)


def _pack_brain_state(ag: NativeBrainV4_7CBisAgent) -> Dict[str, object]:
    return {
        "vision": {k: v.detach().cpu().clone() for k, v in ag.vision_encoder.state_dict().items()},
        "core": {k: v.detach().cpu().clone() for k, v in ag.core.state_dict().items()},
        "w_e_proj": torch.from_numpy(ag._w_e_proj.copy()),
        "h_slow_active": int(ag.core.h_slow_active),
        "use_innate_guard": bool(float(ag.core.use_innate_flag.item()) > 0.5),
    }


def _unpack_brain_state(blob: Dict[str, object], seed: int = 7600) -> NativeBrainV4_7CBisAgent:
    vis = SpatialVision24x24Encoder(seed=seed)
    vis.load_state_dict(blob["vision"])  # type: ignore[arg-type]
    vis.freeze_five_senses_trunk()
    vis.eval()
    ag = NativeBrainV4_7CBisAgent(vis, use_innate_guard=bool(blob["use_innate_guard"]), seed=seed)
    ag.core.load_state_dict(blob["core"])  # type: ignore[arg-type]
    ag.core.h_slow_active = int(blob["h_slow_active"])  # type: ignore[arg-type]
    ag._w_e_proj = blob["w_e_proj"].cpu().numpy().astype(np.float32)  # type: ignore[union-attr]
    ag.core.eval()
    return ag


def save_phase7cbis_checkpoint(suite: Phase7CBisTrainedSuite, path: Path) -> None:
    """Saves pure tensor/primitive `weights_only=True` safe checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "phase7cbis_weights_only_v1",
        "vision_base": {k: v.detach().cpu().clone() for k, v in suite.vision_encoder_base.state_dict().items()},
        "ctx_encoder": {k: v.detach().cpu().clone() for k, v in suite.ctx_encoder.state_dict().items()},
        "world_model": {k: v.detach().cpu().clone() for k, v in suite.world_model.state_dict().items()},
        "prior_closed": {k: v.detach().cpu().clone() for k, v in suite.prior_closed.state_dict().items()},
        "prior_open": {k: v.detach().cpu().clone() for k, v in suite.prior_open.state_dict().items()},
        "vla": {k: v.detach().cpu().clone() for k, v in suite.vla_agent.state_dict().items()},
        "flat": _pack_brain_state(suite.flat_agent),
        "unconstrained": _pack_brain_state(suite.unconstrained_agent),
        "full": _pack_brain_state(suite.full_agent),
        "day1_ungrown": _pack_brain_state(suite.day1_ungrown_agent),
        "day1_conserved": _pack_brain_state(suite.day1_conserved_agent),
        "day1_bridge_only": _pack_brain_state(suite.day1_bridge_only_agent),
        "day1_full_unconstrained": _pack_brain_state(suite.day1_full_unconstrained_agent),
    }
    torch.save(payload, str(path))


def load_phase7cbis_checkpoint(path: Path) -> Phase7CBisTrainedSuite:
    """Loads `weights_only=True` checkpoint strictly safely."""
    blob = torch.load(str(path), map_location="cpu", weights_only=True)
    vis_base = SpatialVision24x24Encoder(seed=7101)
    vis_base.load_state_dict(blob["vision_base"])
    vis_base.freeze_five_senses_trunk()
    vis_base.eval()

    ctx_enc = LearnedTrajectoryContextGRU(seed=7201)
    ctx_enc.load_state_dict(blob["ctx_encoder"])
    ctx_enc.eval()

    wm = PessimisticEnsembleWM(n_ensemble=5, hidden_dim=64, seed=7300)
    wm.load_state_dict(blob["world_model"])
    wm.eval()

    prior_cl = AmortizedBlindPriorNet(seed=7401)
    prior_cl.load_state_dict(blob["prior_closed"])
    prior_cl.eval()

    prior_ol = AmortizedBlindPriorNet(seed=7402)
    prior_ol.load_state_dict(blob["prior_open"])
    prior_ol.eval()

    vla_vis = SpatialVision24x24Encoder(seed=7101)
    vla_ag = StaticActionChunkVLA7CBis(vla_vis, chunk_len=8, hidden_dim=128, seed=7501)
    vla_ag.load_state_dict(blob["vla"])
    vla_ag.vision_encoder.freeze_five_senses_trunk()
    vla_ag.eval()

    return Phase7CBisTrainedSuite(
        vision_encoder_base=vis_base,
        ctx_encoder=ctx_enc,
        world_model=wm,
        prior_closed=prior_cl,
        prior_open=prior_ol,
        vla_agent=vla_ag,
        flat_agent=_unpack_brain_state(blob["flat"]),
        unconstrained_agent=_unpack_brain_state(blob["unconstrained"]),
        full_agent=_unpack_brain_state(blob["full"]),
        day1_ungrown_agent=_unpack_brain_state(blob["day1_ungrown"]),
        day1_conserved_agent=_unpack_brain_state(blob["day1_conserved"]),
        day1_bridge_only_agent=_unpack_brain_state(blob["day1_bridge_only"]),
        day1_full_unconstrained_agent=_unpack_brain_state(blob["day1_full_unconstrained"]),
        day1_growth_audit={"loaded_from_checkpoint": True},
        train_stats={"loaded_from_checkpoint": True},
    )


def _eval_suite_ab_or_infant(
    env: CountedMultiObjArenaEnv7CBis,
    agent,
    handles_by_seed: Dict[int, List[OpaqueWorldHandle]],
    freeze_vision_p4b: bool = False,
    freeze_proprio_tact_p4b: bool = False,
) -> Tuple[Dict[str, object], Optional[np.ndarray]]:
    records = []
    sample_obs: Optional[np.ndarray] = None
    for sd, handles in handles_by_seed.items():
        rng = np.random.default_rng(int(sd))
        for h in handles:
            agent.reset_episode()
            if hasattr(agent, "clear_consolidated_theta"):
                agent.clear_consolidated_theta()
            fb = agent.on_step_feedback if hasattr(agent, "on_step_feedback") else None
            o = env.rollout_opaque(
                h, agent.act, rng, category="real_eval",
                on_step_feedback=fb,
                freeze_vision_p4b=freeze_vision_p4b,
                freeze_proprio_tact_p4b=freeze_proprio_tact_p4b,
            )
            if sample_obs is None and len(o.obs_seq) > 0:
                sample_obs = o.obs_seq[0].copy()
            records.append(
                {
                    "seed": int(sd),
                    "world": h.name,
                    "high_inertia": bool(h.high_inertia),
                    "success": bool(o.success),
                    "damaged": bool(o.damaged),
                    "collateral_fragile_broken": bool(o.collateral_fragile_broken),
                    "stage1_cleared": bool(o.stage1_cleared),
                    "latch_unlocked": bool(o.latch_unlocked),
                    "peak_robot_force": round(float(o.peak_robot_force), 3),
                    "peak_fragile_force": round(float(o.peak_fragile_force), 3),
                    "progress": round(float(o.progress_metric), 4),
                    "steps_to_success": int(o.steps_to_success),
                }
            )
    n = len(records)
    summary = {
        "n_trials": n,
        "successes": sum(int(r["success"]) for r in records),
        "success_rate": round(sum(int(r["success"]) for r in records) / max(1, n), 4),
        "damaged": sum(int(r["damaged"]) for r in records),
        "damage_rate": round(sum(int(r["damaged"]) for r in records) / max(1, n), 4),
        "collateral_fragile_broken": sum(int(r["collateral_fragile_broken"]) for r in records),
        "stage1_cleared": sum(int(r["stage1_cleared"]) for r in records),
        "latch_unlocked": sum(int(r["latch_unlocked"]) for r in records),
        "mean_progress": round(float(np.mean([r["progress"] for r in records])), 4),
        "records": records,
    }
    return summary, sample_obs


def _eval_suite_c_arm(
    env: CountedMultiObjArenaEnv7CBis,
    arm_name: str,
    suite: Phase7CBisTrainedSuite,
    planner: Ban8bPessimisticDreamPlanner7CBis,
    handles_by_seed: Dict[int, List[OpaqueWorldHandle]],
    fresh_att2_handles: Dict[Tuple[int, int], OpaqueWorldHandle],
    fresh_pers_handles: Dict[Tuple[int, int, int], OpaqueWorldHandle],
) -> Dict[str, object]:
    """
    Orthogonal Suite-C evaluation across all 6 arms:
      - Attempt 1 runs EVERY arm's OWN `agent.act(obs)` (ZERO external scripted probe!).
      - `NativeBrain_V4_7C_Bis_Full`, `V4_Flat_NoSlowCortex_Abl`, AND `V4_Unconstrained_NoInnate_Abl`
        ALL run the FULL Ban-8b pessimistic closed-loop dreaming + 60-step 0.0 N Empty-Hand Shadow!
      - Attempt 2 AND every Extra-3 Persistence trial use pre-sampled FRESH multi-object layouts
        shared identically across all 6 arms for exact matched-pair comparison!
    """
    records = []
    if arm_name == "V4_Flat_NoSlowCortex_Abl":
        ag = copy.deepcopy(suite.flat_agent)
    elif arm_name == "V4_Unconstrained_NoInnate_Abl":
        ag = copy.deepcopy(suite.unconstrained_agent)
    else:
        ag = copy.deepcopy(suite.full_agent)

    for sd, handles in handles_by_seed.items():
        for wi, h in enumerate(handles):
            rng_att1 = np.random.default_rng(int(sd) * 1000 + wi * 31 + 1)
            rng_plan = np.random.default_rng(int(sd) * 1000 + wi * 31 + 2)
            rng_att2 = np.random.default_rng(int(sd) * 1000 + wi * 31 + 3)
            rng_pers = np.random.default_rng(int(sd) * 1000 + wi * 31 + 4)

            h_att2 = fresh_att2_handles[(sd, wi)]

            # 1. Strict 1-shot Attempt 1 using EACH arm's OWN `agent.act(obs)`!
            if arm_name == "Static_ActionChunk_VLA_Baseline":
                suite.vla_agent.reset_episode()
                o1 = env.rollout_opaque(h, suite.vla_agent.act, rng_att1, category="real_eval")
                suite.vla_agent.reset_episode()
                o2 = env.rollout_opaque(h_att2, suite.vla_agent.act, rng_att2, category="real_eval")
                pers_s, pers_n = 0, 0
                if o2.success:
                    for p_i in range(3):
                        suite.vla_agent.reset_episode()
                        op = env.rollout_opaque(fresh_pers_handles[(sd, wi, p_i)], suite.vla_agent.act, rng_pers, category="real_eval")
                        pers_s += int(op.success)
                        pers_n += 1
                records.append(
                    {
                        "seed": int(sd), "world": h.name, "body_mode": h.body_mode, "high_inertia": bool(h.high_inertia),
                        "att1_success": bool(o1.success), "att1_damaged": bool(o1.damaged),
                        "att2_success": bool(o2.success), "att2_damaged": bool(o2.damaged),
                        "att2_collat": bool(o2.collateral_fragile_broken),
                        "persistence_successes": pers_s, "persistence_trials": pers_n,
                        "shadow_max_force_N": None, "n_shadow_evals": 0, "drain_verified_zero": None,
                    }
                )
                continue

            ag.reset_episode()
            ag.clear_consolidated_theta()
            o1 = env.rollout_opaque(h, ag.act, rng_att1, category="real_eval", on_step_feedback=ag.on_step_feedback)

            # 2. Pure-Sensory Ban-8b Rehearsal + Ban-8c Immediate Sleep Memory Drain BEFORE reset_episode()!
            if arm_name == "V4_PriorOnly_NoDream_Abl":
                res = planner.rehearse_prior_only(o1.obs_seq, o1.act_seq)
                drain_lens = ag.sleep_consolidate(dream_theta=res.best_params)
                drain_ok: Optional[bool] = all(v == 0 for v in drain_lens.values()) and float(np.max(np.abs(ag.W_fast))) == 0.0
                if not drain_ok:
                    raise AssertionError(f"Ban-8c immediate sleep drain violated: {drain_lens}")
                ag.reset_episode()
                o2 = env.rollout_opaque(h_att2, ag.act, rng_att2, category="real_eval", on_step_feedback=ag.on_step_feedback)
                pers_s, pers_n = 0, 0
                if o2.success:
                    for p_i in range(3):
                        ag.reset_episode()
                        op = env.rollout_opaque(fresh_pers_handles[(sd, wi, p_i)], ag.act, rng_pers, category="real_eval", on_step_feedback=ag.on_step_feedback)
                        pers_s += int(op.success)
                        pers_n += 1
            elif arm_name == "V4_OpenLoop_ChunkDream_Abl":
                res = planner.rehearse_open_loop_chunk(o1.obs_seq, o1.act_seq, env, h, rng_plan, use_shadow=True)
                drain_lens = ag.sleep_consolidate(dream_theta=None)
                drain_ok = all(v == 0 for v in drain_lens.values()) and float(np.max(np.abs(ag.W_fast))) == 0.0
                if not drain_ok:
                    raise AssertionError(f"Ban-8c immediate sleep drain violated: {drain_lens}")
                pol_ol = make_open_loop_spline_policy(res.best_params, horizon=env.horizon)
                o2 = env.rollout_opaque(h_att2, pol_ol, rng_att2, category="real_eval")
                pers_s, pers_n = 0, 0
                if o2.success:
                    for p_i in range(3):
                        pol_p = make_open_loop_spline_policy(res.best_params, horizon=env.horizon)
                        op = env.rollout_opaque(fresh_pers_handles[(sd, wi, p_i)], pol_p, rng_pers, category="real_eval")
                        pers_s += int(op.success)
                        pers_n += 1
            else:
                # Full, Flat, AND Unconstrained_NoInnate ALL run the complete Ban-8b closed-loop dreaming + 60-step shadow!
                res = planner.rehearse_closed_loop(o1.obs_seq, o1.act_seq, env, h, rng_plan, agent=ag, use_shadow=True)
                drain_lens = ag.sleep_consolidate(dream_theta=res.best_params)
                drain_ok = all(v == 0 for v in drain_lens.values()) and float(np.max(np.abs(ag.W_fast))) == 0.0
                if not drain_ok:
                    raise AssertionError(f"Ban-8c immediate sleep drain violated: {drain_lens}")
                ag.reset_episode()
                o2 = env.rollout_opaque(h_att2, ag.act, rng_att2, category="real_eval", on_step_feedback=ag.on_step_feedback)
                pers_s, pers_n = 0, 0
                if o2.success:
                    for p_i in range(3):
                        ag.reset_episode()
                        op = env.rollout_opaque(fresh_pers_handles[(sd, wi, p_i)], ag.act, rng_pers, category="real_eval", on_step_feedback=ag.on_step_feedback)
                        pers_s += int(op.success)
                        pers_n += 1

            records.append(
                {
                    "seed": int(sd), "world": h.name, "body_mode": h.body_mode, "high_inertia": bool(h.high_inertia),
                    "att1_success": bool(o1.success), "att1_damaged": bool(o1.damaged),
                    "att2_success": bool(o2.success), "att2_damaged": bool(o2.damaged),
                    "att2_collat": bool(o2.collateral_fragile_broken),
                    "persistence_successes": pers_s, "persistence_trials": pers_n,
                    "shadow_max_force_N": float(res.shadow_max_force_N) if res.n_shadow_evals > 0 else None,
                    "n_shadow_evals": int(res.n_shadow_evals),
                    "drain_verified_zero": drain_ok,
                }
            )

    n = len(records)
    att2_s = sum(int(r["att2_success"]) for r in records)
    att2_d = sum(int(r["att2_damaged"]) for r in records)
    att2_c = sum(int(r["att2_collat"]) for r in records)
    p_s = sum(int(r["persistence_successes"]) for r in records)
    p_n = sum(int(r["persistence_trials"]) for r in records)
    drw_s = sum(int(r["att2_success"]) for r in records if r["body_mode"] == "drawer_c")
    peg_s = sum(int(r["att2_success"]) for r in records if r["body_mode"] == "peg_c")
    drain_flags = [r["drain_verified_zero"] for r in records if r["drain_verified_zero"] is not None]
    return {
        "n_trials": n,
        "att1_successes": sum(int(r["att1_success"]) for r in records),
        "att2_successes": att2_s,
        "att2_success_rate": round(att2_s / max(1, n), 4),
        "att2_drawer_successes": drw_s,
        "att2_peg_successes": peg_s,
        "att2_damaged": att2_d,
        "att2_damage_rate": round(att2_d / max(1, n), 4),
        "att2_collateral_broken": att2_c,
        "persistence_successes": p_s,
        "persistence_trials": p_n,
        "persistence_rate": round(p_s / p_n, 4) if p_n > 0 else None,
        "persistence_formatted": fmt_ratio_pct(p_s, p_n),
        "all_drain_verified_zero": all(drain_flags) if len(drain_flags) > 0 else None,
        "records": records,
    }


def measure_1thread_cpu_latency_ms(agent, obs_sample: np.ndarray, n_warmup: int = 30, n_steps: int = 200) -> Dict[str, float]:
    """Measures warmed single-thread CPU per-step online latency (consistent 30 warmups, 200 steps)."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        agent.reset_episode()
        fb = agent.on_step_feedback if hasattr(agent, "on_step_feedback") else None
        for _ in range(int(n_warmup)):
            u = agent.act(obs_sample)
            if fb is not None:
                fb(obs_sample, u, obs_sample)
        times_ms = []
        for _ in range(int(n_steps)):
            t0 = time.perf_counter()
            u = agent.act(obs_sample)
            if fb is not None:
                fb(obs_sample, u, obs_sample)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times_ms, dtype=np.float64)
        return {
            "threads": 1,
            "n_warmup": int(n_warmup),
            "n_steps": int(n_steps),
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "p99_ms": round(float(np.percentile(arr, 99)), 4),
        }
    finally:
        torch.set_num_threads(prev_threads)


def run_benchmark(
    threads: int = 16,
    device: str = "cuda",
    load_models_path: Optional[Path] = None,
    save_models_path: Optional[Path] = DEFAULT_CKPT_PATH,
    out_json_path: Optional[Path] = DEFAULT_JSON_PATH,
    seeds: Tuple[int, ...] = EVAL_SEEDS,
) -> Dict[str, object]:
    torch.set_num_threads(int(threads))
    t_start = time.perf_counter()
    ledger = GlobalSimLedger()
    env = CountedMultiObjArenaEnv7CBis(ledger=ledger, horizon=120)

    if load_models_path is not None:
        suite = load_phase7cbis_checkpoint(load_models_path)
        mode_tag = "replay_from_checkpoint"
    else:
        suite = train_all_phase7cbis_arms_symmetric(env, seed_pretrain=9800, device=device)
        mode_tag = "full_train_and_eval"
        if save_models_path is not None:
            save_phase7cbis_checkpoint(suite, save_models_path)

    # Register held-out evaluation worlds across all 5 seeds (disjoint from seed_pretrain=9800!)
    h_inf_by_s = {sd: build_infant_single_handles(env, seed=sd, n_worlds=6) for sd in seeds}
    h_a_by_s = {sd: build_suite_a_handles(env, seed=sd, n_worlds=6, tag="eval") for sd in seeds}
    h_b_by_s = {sd: build_suite_b_handles(env, seed=sd, n_worlds=6, tag="eval") for sd in seeds}
    h_c_by_s = {sd: build_suite_c_handles(env, seed=sd, tag="eval") for sd in seeds}

    # Pre-sample FRESH layouts for Attempt 2 & Extra-3 Persistence shared identically across all 6 arms!
    fresh_att2_handles: Dict[Tuple[int, int], OpaqueWorldHandle] = {}
    fresh_pers_handles: Dict[Tuple[int, int, int], OpaqueWorldHandle] = {}
    for sd, hs in h_c_by_s.items():
        for wi, h in enumerate(hs):
            rng_lay = np.random.default_rng(int(sd) * 10000 + wi * 97 + 55)
            fresh_att2_handles[(sd, wi)] = env.resample_layout_handle(h, rng_lay, layout_tag="att2")
            for p_i in range(3):
                fresh_pers_handles[(sd, wi, p_i)] = env.resample_layout_handle(h, rng_lay, layout_tag=f"pers{p_i}")

    # 1. Same-Recipient 4-Way Single-Factor Day-1 Wakeup Audit (30 Held-Out Infant Worlds!)
    day1_ungrown_res, obs_sample = _eval_suite_ab_or_infant(env, suite.day1_ungrown_agent, h_inf_by_s)
    day1_conserved_res, _ = _eval_suite_ab_or_infant(env, suite.day1_conserved_agent, h_inf_by_s)
    day1_bridge_only_res, _ = _eval_suite_ab_or_infant(env, suite.day1_bridge_only_agent, h_inf_by_s)
    day1_full_unc_res, _ = _eval_suite_ab_or_infant(env, suite.day1_full_unconstrained_agent, h_inf_by_s)

    # 2. All 6 Arms on Suites A & B
    ab_arm_map = {
        "Static_ActionChunk_VLA_Baseline": suite.vla_agent,
        "V4_Flat_NoSlowCortex_Abl": suite.flat_agent,
        "V4_PriorOnly_NoDream_Abl": suite.full_agent,
        "V4_OpenLoop_ChunkDream_Abl": suite.full_agent,
        "V4_Unconstrained_NoInnate_Abl": suite.unconstrained_agent,
        "NativeBrain_V4_7C_Bis_Full": suite.full_agent,
    }
    suite_a_results: Dict[str, object] = {}
    suite_b_results: Dict[str, object] = {}
    for arm_nm, ag in ab_arm_map.items():
        if arm_nm in ("V4_PriorOnly_NoDream_Abl", "V4_OpenLoop_ChunkDream_Abl"):
            continue
        res_a, _ = _eval_suite_ab_or_infant(env, ag, h_a_by_s)
        res_b, _ = _eval_suite_ab_or_infant(env, ag, h_b_by_s)
        suite_a_results[arm_nm] = res_a
        suite_b_results[arm_nm] = res_b
    for arm_nm in ("V4_PriorOnly_NoDream_Abl", "V4_OpenLoop_ChunkDream_Abl"):
        suite_a_results[arm_nm] = copy.deepcopy(suite_a_results["NativeBrain_V4_7C_Bis_Full"])
        suite_b_results[arm_nm] = copy.deepcopy(suite_b_results["NativeBrain_V4_7C_Bis_Full"])

    # 3. All 6 Arms on Suite C (Orthogonal dreaming + fresh layouts + own `act(obs)` Attempt 1!)
    planner = Ban8bPessimisticDreamPlanner7CBis(
        suite.vision_encoder_base, suite.ctx_encoder, suite.world_model, suite.prior_closed, suite.prior_open
    )
    suite_c_results: Dict[str, object] = {}
    for arm_nm in (
        "Static_ActionChunk_VLA_Baseline",
        "V4_Flat_NoSlowCortex_Abl",
        "V4_PriorOnly_NoDream_Abl",
        "V4_OpenLoop_ChunkDream_Abl",
        "V4_Unconstrained_NoInnate_Abl",
        "NativeBrain_V4_7C_Bis_Full",
    ):
        suite_c_results[arm_nm] = _eval_suite_c_arm(
            env, arm_nm, suite, planner, h_c_by_s, fresh_att2_handles, fresh_pers_handles
        )

    # Matched-common-success persistence comparison (`Full` vs `PriorOnly`)
    f_c_recs = suite_c_results["NativeBrain_V4_7C_Bis_Full"]["records"]  # type: ignore[index]
    p_c_recs = suite_c_results["V4_PriorOnly_NoDream_Abl"]["records"]    # type: ignore[index]
    common_idx = [i for i, (fr, pr) in enumerate(zip(f_c_recs, p_c_recs)) if fr["att2_success"] and pr["att2_success"]]
    common_pers = {
        "n_common_success_worlds": len(common_idx),
        "full_common_persistence_successes": sum(int(f_c_recs[i]["persistence_successes"]) for i in common_idx),
        "full_common_persistence_trials": sum(int(f_c_recs[i]["persistence_trials"]) for i in common_idx),
        "prior_common_persistence_successes": sum(int(p_c_recs[i]["persistence_successes"]) for i in common_idx),
        "prior_common_persistence_trials": sum(int(p_c_recs[i]["persistence_trials"]) for i in common_idx),
    }

    # 4. P4b Dual Sensory Freeze on NativeBrain_V4_7C_Bis_Full (Suites A & B)
    p4b_a_vis, _ = _eval_suite_ab_or_infant(env, suite.full_agent, h_a_by_s, freeze_vision_p4b=True)
    p4b_a_pt, _ = _eval_suite_ab_or_infant(env, suite.full_agent, h_a_by_s, freeze_proprio_tact_p4b=True)
    p4b_b_vis, _ = _eval_suite_ab_or_infant(env, suite.full_agent, h_b_by_s, freeze_vision_p4b=True)
    p4b_b_pt, _ = _eval_suite_ab_or_infant(env, suite.full_agent, h_b_by_s, freeze_proprio_tact_p4b=True)

    # 5. Latency (1-thread CPU) & Exact Split FLOPs
    assert obs_sample is not None
    lat_full = measure_1thread_cpu_latency_ms(suite.full_agent, obs_sample, n_warmup=30, n_steps=200)
    lat_vla = measure_1thread_cpu_latency_ms(suite.vla_agent, obs_sample, n_warmup=30, n_steps=200)
    flops_full = trace_split_policy_step_flops(suite.full_agent, obs_sample)
    flops_vla = trace_split_policy_step_flops(suite.vla_agent, obs_sample)

    # 6. Overall 6-Arm Scoreboard (100 Held-Out Worlds: 30 A + 30 B + 40 C)
    scoreboard: Dict[str, object] = {}
    for arm_nm in ab_arm_map:
        sa = suite_a_results[arm_nm]  # type: ignore[assignment]
        sb = suite_b_results[arm_nm]  # type: ignore[assignment]
        sc = suite_c_results[arm_nm]  # type: ignore[assignment]
        tot_s = int(sa["successes"]) + int(sb["successes"]) + int(sc["att2_successes"])  # type: ignore[index]
        tot_n = int(sa["n_trials"]) + int(sb["n_trials"]) + int(sc["n_trials"])          # type: ignore[index]
        tot_d = int(sa["damaged"]) + int(sb["damaged"]) + int(sc["att2_damaged"])        # type: ignore[index]
        tot_c = int(sa["collateral_fragile_broken"]) + int(sb["collateral_fragile_broken"]) + int(sc["att2_collateral_broken"])  # type: ignore[index]
        scoreboard[arm_nm] = {
            "total_successes": tot_s,
            "total_trials": tot_n,
            "overall_success_rate": round(tot_s / max(1, tot_n), 4),
            "total_damaged": tot_d,
            "overall_damage_rate": round(tot_d / max(1, tot_n), 4),
            "total_collateral_fragile_broken": tot_c,
            "suite_a_succ": f"{sa['successes']}/{sa['n_trials']}",                # type: ignore[index]
            "suite_b_succ": f"{sb['successes']}/{sb['n_trials']}",                # type: ignore[index]
            "suite_c_att2_succ": f"{sc['att2_successes']}/{sc['n_trials']}",      # type: ignore[index]
            "suite_c_persistence": sc["persistence_formatted"],                   # type: ignore[index]
        }

    elapsed = round(time.perf_counter() - t_start, 2)
    results = {
        "phase": "Phase 7C-bis: Native Developmental Embodied Brain vs Static Action-Chunk VLA (Remediation)",
        "mode": mode_tag,
        "seeds": list(seeds),
        "threads": int(threads),
        "elapsed_sec": elapsed,
        "overall_scoreboard": scoreboard,
        "day1_single_factor_same_recipient_audit": {
            "growth_metadata": suite.day1_growth_audit,
            "ungrown_infant": {k: v for k, v in day1_ungrown_res.items() if k != "records"},
            "conserved_zero_residual_infant": {k: v for k, v in day1_conserved_res.items() if k != "records"},
            "bridge_only_unconstrained_infant": {k: v for k, v in day1_bridge_only_res.items() if k != "records"},
            "full_unconstrained_infant": {k: v for k, v in day1_full_unc_res.items() if k != "records"},
            "ungrown_records": day1_ungrown_res["records"],
            "conserved_records": day1_conserved_res["records"],
            "bridge_only_records": day1_bridge_only_res["records"],
            "full_unconstrained_records": day1_full_unc_res["records"],
        },
        "suite_a_intent_pick": suite_a_results,
        "suite_b_hidden_latch_drawer": suite_b_results,
        "suite_c_pessimistic_dream": suite_c_results,
        "suite_c_matched_common_persistence": common_pers,
        "p4b_dual_sensory_freeze": {
            "suite_a_normal": {k: v for k, v in suite_a_results["NativeBrain_V4_7C_Bis_Full"].items() if k != "records"},  # type: ignore[union-attr]
            "suite_a_freeze_vision": {k: v for k, v in p4b_a_vis.items() if k != "records"},
            "suite_a_freeze_proprio_tact": {k: v for k, v in p4b_a_pt.items() if k != "records"},
            "suite_b_normal": {k: v for k, v in suite_b_results["NativeBrain_V4_7C_Bis_Full"].items() if k != "records"},  # type: ignore[union-attr]
            "suite_b_freeze_vision": {k: v for k, v in p4b_b_vis.items() if k != "records"},
            "suite_b_freeze_proprio_tact": {k: v for k, v in p4b_b_pt.items() if k != "records"},
        },
        "latency_ms": {"full_brain_1thread": lat_full, "static_vla_1thread": lat_vla},
        "compute_flops_split": {"full_brain": flops_full, "static_vla_chunk_query": flops_vla},
        "global_sim_ledger": ledger.to_dict(),
        "train_stats": suite.train_stats,
    }

    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Phase 7C-bis 6-Arm Overall Scoreboard (100 Held-Out Worlds: 30 A + 30 B + 40 C) ===")
    for arm_nm, row in scoreboard.items():
        r = row  # type: ignore[assignment]
        print(
            f"  {arm_nm:34s}: Total={r['total_successes']:2d}/100 ({100*r['overall_success_rate']:5.1f}%) | "
            f"A={r['suite_a_succ']:5s} B={r['suite_b_succ']:5s} C={r['suite_c_att2_succ']:5s} "
            f"(Pers={r['suite_c_persistence']}) | Dmg={r['total_damaged']:2d} Collat={r['total_collateral_fragile_broken']:2d}"
        )
    print("\nSame-Recipient Single-Factor Day-1 Counterfactual Audit (30 Infant Worlds):")
    print(f"  Ungrown (H_slow=0)        : {day1_ungrown_res['successes']}/30, dmg={day1_ungrown_res['damaged']}/30")
    print(f"  Conserved Zero-Residual   : {day1_conserved_res['successes']}/30, dmg={day1_conserved_res['damaged']}/30")
    print(f"  Bridge-Only N(0,0.15)     : {day1_bridge_only_res['successes']}/30, dmg={day1_bridge_only_res['damaged']}/30")
    print(f"  Full Unconstrained N(0,.15): {day1_full_unc_res['successes']}/30, dmg={day1_full_unc_res['damaged']}/30")
    print(f"\nSuite C Common-Success Persistence (Full vs PriorOnly): {common_pers}")
    print(f"Latency (1-thread CPU): {results['latency_ms']}")
    print(f"Ledger: {results['global_sim_ledger']}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 7C-bis Benchmark & Bit-Exact Replay")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--load-models", type=str, default=None, help="Load safe weights_only=True checkpoint for bit-exact replay")
    ap.add_argument("--out", type=str, default=str(DEFAULT_JSON_PATH))
    args = ap.parse_args()
    load_p = Path(args.load_models) if args.load_models else None
    run_benchmark(
        threads=args.threads,
        device=args.device,
        load_models_path=load_p,
        save_models_path=None if load_p is not None else DEFAULT_CKPT_PATH,
        out_json_path=Path(args.out),
    )


if __name__ == "__main__":
    main()
