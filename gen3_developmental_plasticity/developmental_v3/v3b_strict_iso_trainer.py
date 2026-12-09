"""
Phase 6A-bis (V3b): Zero-Confounder Strict Iso-Interaction & Multi-Seed Developmental Trainer
(`developmental_plasticity_v3/v3b_strict_iso_trainer.py`).

Directly resolves every scientific control & accounting finding from Codex's Phase 6A audit:
  1. ZERO-DIFFERENCE Rollout Ledger (`Δrollouts == 0` across ALL 7 arms to the exact single episode):
     - Every single rollout executed during training (ES population + initial eval + top-3 elitist rechecks
       + mid/end checks + stage congestion gate checks + milestone evals + final 4-stack evals) is counted
       in `actual_total_train_rollouts` and matched identically across Fixed and Developmental arms.
     - Ban 6d zero-shock (`<= 1e-6`) and 1st-wakeup fragile episode checks run strictly in a separate
       read-only post-training verification pass on saved pre/post growth snapshots (never touching training
       weights or training rollout budgets, logged separately in `verification_rollouts`).
  2. ZERO Optimizer Confounders:
     - ALL 7 arms use the EXACT SAME `sig_hi = 0.095`, `sig_lo = 0.022`, `lr = 0.022`, and block-sparse
       multi-scale heavy-tail rank-NES (`[1.0x, 2.5x, 5.0x]`, all pairs included weighted by `1/scales`,
       1/3-block masking on bold pairs) across the EXACT SAME 4-stage curriculum + 4-stack polish.
     - Includes `DevGrow_Hybrid_NoStiff` (`plast_mask = 1.0`, 100% identical optimizer to `Fixed_Expanded_Day0`!)
       alongside biological parent-stiffness arms (`parent_stiff = 0.22`) to cleanly separate infant-bottleneck
       growth from synaptic stiffness consolidation!
  3. Complete Analytical FLOP Accounting (including matmuls, routing reductions, and elementwise ops across
     100% of actual training rollouts) + Multi-Seed Training Variance (`train_seeds = 9200, 9300`).
  4. ZERO offline open-loop trajectory MSE imitation distillation, ZERO `task_cue`, ZERO `damaged_t`,
     ZERO `w_star`, ZERO regime labels, and automatic `geom_bodyid` full-geom contact telemetry.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import multiprocessing as mp
import pathlib
import time
from typing import Dict, List, Optional, Tuple
import mujoco
import numpy as np
import torch

from developmental_v3.v3_arena_env import (
    V3_REGIMES,
    V3SensoryArenaEnv,
    V3WorldSpec,
    build_v3_mjcf,
)
from developmental_v3.v3_developmental_agent import (
    DevelopmentalNeuromodCore,
    DevelopmentalPlasticityV3Agent,
    V3Config,
)
from developmental_v3.v3_growth_operators import (
    GrowthOperator,
    SlowHierarchyStackOperator,
    WidthMitosisOperator,
)
from developmental_v3.v3_latent_stack import (
    V3LatentJacobianNet,
    V3LatentNominalRefTwin,
    V3SensoryLatentJEPA,
    V3SlowBaseMLP,
    train_v3_nominal_latent_stack,
)

_W_ENV = None
_W_STACKS = None
_W_SPECS = None
_W_MODELS = None
_W_DATAS = None
_W_AGENTS: Dict[Tuple[int, int, int], List[DevelopmentalPlasticityV3Agent]] = {}

# Strictly identical 4-stage curriculum + 4-stack polish across ALL 7 arms and ALL training seeds
CURRICULUM_STAGES: List[Tuple[str, Tuple[int, ...], int, int]] = [
    ("Stage1_Infant_Gentle", (0, 1, 2, 5, 9), 18, 48),
    ("Stage2_Load_Friction", (0, 1, 2, 3, 4, 5, 6, 9), 22, 48),
    ("Stage3_Chamfer_Pegs", (0, 1, 2, 3, 4, 5, 6, 9, 10, 11), 26, 48),
    ("Stage4_Blind_Interlocks", (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), 30, 48),
]
POLISH_GENS = 10
POLISH_POP = 32
_FRAGILE_WIS = (1, 2)


def exact_core_flops_per_step(core: DevelopmentalNeuromodCore) -> int:
    """
    Complete analytical FLOPs per control step for `DevelopmentalNeuromodCore.step()`:
      - Router matmul + softmax: 2*K*D + 4*K
      - Fast CTRNN bank (in + rec + tanh/lerp + out + bias): 2*K*(Hf*D + Hf*Hf + O*Hf) + 6*K*Hf + K*O
      - Routing reductions (`raw_fast`, `r_f_agg`): 2*K*O + 2*K*Hf
      - Slow cortex layer (in + rec + tanh/lerp + out): 2*Hs*(D + Hf + Hs + O) + 6*Hs
      - Output activations (sigmoid/tanh/scale): 3*O
    """
    K, Hf, Hs, D, O = core.n_branches, core.h_fast, core.h_slow, core.IN_DIM, core.OUT_DIM
    matmul_flops = 2 * (K * D + K * (Hf * D + Hf * Hf + O * Hf) + Hs * (D + Hf + Hs + O))
    routing_red_flops = 2 * K * (O + Hf)
    elem_flops = 4 * K + 6 * K * Hf + K * O + 6 * Hs + 3 * O
    return int(matmul_flops + routing_red_flops + elem_flops)


def build_v3b_training_worlds(train_seed: int = 9200) -> List[V3WorldSpec]:
    """12 balanced training worlds across all 3 families with randomized RGB-D surface colors."""
    base_specs = [
        V3_REGIMES["Cup_Nominal"],
        V3_REGIMES["Cup_FragileGlass"],
        V3WorldSpec(
            "Cup_FragileThin_Train", "cup_lift", "fragile_train",
            cup_mass=0.16, cup_friction=0.80, damage_force_limit=17.5,
        ),
        V3_REGIMES["Cup_HeavySlippery"],
        V3WorldSpec(
            "Cup_HeavySlip2_Train", "cup_lift", "heavy_train",
            cup_mass=0.56, cup_friction=0.46, damage_force_limit=75.0,
        ),
        V3_REGIMES["Drawer_Normal"],
        V3_REGIMES["Drawer_Sticky"],
        V3_REGIMES["Drawer_PushToRelease"],
        V3_REGIMES["Drawer_InterlockSideLatch"],
        V3_REGIMES["Peg_Nominal"],
        V3_REGIMES["Peg_OffsetPos"],
        V3_REGIMES["Peg_OffsetNeg"],
    ]
    crng = np.random.default_rng(train_seed + 999)
    return [
        dataclasses.replace(
            sp,
            obj_rgba=(float(crng.uniform(0.15, 0.90)), float(crng.uniform(0.15, 0.90)), float(crng.uniform(0.15, 0.90)), 1.0),
        )
        for sp in base_specs
    ]


def _score_closed_loop(out, horizon: int) -> float:
    """Universal pure closed-loop physical outcome + survival + bounded intrinsic sensory-excitation tie-breaker."""
    sens_vel = float(np.mean(np.linalg.norm(np.diff(out.obs_seq[:, :22], axis=0), axis=-1)))
    prop_std = float(np.mean(np.std(out.obs_seq[:, :5], axis=0)))
    curiosity = 0.0 if (out.success or out.damaged) else min(0.50, 1.0 * sens_vel + 0.8 * prop_std)
    return (
        (6.0 if out.success else 0.0)
        + (0.0 if out.damaged else 3.0 * min(out.progress_metric, 1.2))
        + curiosity
        - (9.5 if out.damaged else 0.0)
        - 0.015 * out.peak_contact_force
        - 0.45 * (out.steps_to_success / float(horizon))
    )


def _init_worker(train_seed: int, stack_sds: List[Tuple[dict, dict, dict, dict]], specs: List[V3WorldSpec]) -> None:
    global _W_ENV, _W_STACKS, _W_SPECS, _W_MODELS, _W_DATAS, _W_AGENTS
    torch.set_num_threads(1)
    _W_ENV = V3SensoryArenaEnv(seed=train_seed, horizon=90)
    _W_STACKS = []
    for j_sd, jn_sd, b_sd, t_sd in stack_sds:
        j = V3SensoryLatentJEPA(); j.load_state_dict(j_sd); j.eval()
        jn = V3LatentJacobianNet(); jn.load_state_dict(jn_sd); jn.eval()
        b = V3SlowBaseMLP(); b.load_state_dict(b_sd); b.eval()
        tw = V3LatentNominalRefTwin(); tw.load_state_dict(t_sd); tw.eval()
        _W_STACKS.append((j, jn, b, tw))
    _W_SPECS = specs
    _W_MODELS = [mujoco.MjModel.from_xml_string(build_v3_mjcf(sp)) for sp in specs]
    _W_DATAS = [mujoco.MjData(m) for m in _W_MODELS]
    _W_AGENTS = {}


def _get_worker_agents(topo: Tuple[int, int, int]) -> List[DevelopmentalPlasticityV3Agent]:
    if topo not in _W_AGENTS:
        K, Hf, Hs = topo
        ags = []
        for k, (j, jn, b, tw) in enumerate(_W_STACKS):
            core = DevelopmentalNeuromodCore(n_branches=K, h_fast=Hf, h_slow=Hs).eval()
            ags.append(DevelopmentalPlasticityV3Agent(
                j, jn, b, tw, core,
                cfg=V3Config(use_wake_sleep=False, use_neuromod=True, use_fast_weights=True),
                seed=9200 + k,
            ))
        _W_AGENTS[topo] = ags
    return _W_AGENTS[topo]


def _eval_candidate(args: Tuple[Tuple[int, int, int], np.ndarray, Tuple[int, ...], int, int]) -> Tuple[float, List[float], int, List[bool], List[bool], int]:
    topo, theta, world_idxs, eval_seed, n_stacks = args
    ags = _get_worker_agents(topo)
    rs: List[float] = []
    oks: List[bool] = []
    dmgs: List[bool] = []
    n_ok = 0
    n_rollouts = 0
    for s_k in range(n_stacks):
        ag = ags[s_k]
        ag.neuromod.set_flat_params(theta)
        for wi in world_idxs:
            ag.reset_episode()
            out = _W_ENV.rollout_spec(
                _W_SPECS[wi], _W_MODELS[wi], _W_DATAS[wi], ag.act,
                np.random.default_rng(eval_seed * 100 + s_k * 23 + wi),
                on_step_feedback=ag.on_step_feedback,
            )
            n_rollouts += 1
            rs.append(_score_closed_loop(out, _W_ENV.horizon))
            ok_i = bool(out.success and (not out.damaged))
            oks.append(ok_i)
            dmgs.append(bool(out.damaged))
            if ok_i:
                n_ok += 1
    return float(np.mean(rs)), rs, n_ok, oks, dmgs, n_rollouts


def _eval_full_12(pool, topo: Tuple[int, int, int], theta: np.ndarray, n_stacks: int, seeds: Tuple[int, ...] = (0, 1)) -> Dict[str, object]:
    all_w = tuple(range(12))
    res = pool.map(_eval_candidate, [(topo, theta, all_w, s, n_stacks) for s in seeds])
    return {
        "mean_score": float(np.mean([r[0] for r in res])),
        "n_ok": int(sum(r[2] for r in res)),
        "max_ok": len(seeds) * n_stacks * 12,
        "n_dmg": int(sum(sum(1 for d in r[4] if d) for r in res)),
        "frag_ok": int(sum(1 for r in res for sk in range(n_stacks) for fw in _FRAGILE_WIS if r[3][sk * 12 + fw])),
        "frag_tot": len(seeds) * n_stacks * len(_FRAGILE_WIS),
        "oks_s0": res[0][3][:12],
        "rollouts": int(sum(r[5] for r in res)),
    }


def _nes_rank_utilities(scores: np.ndarray) -> np.ndarray:
    n = len(scores)
    order = np.argsort(-scores)
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(1, n + 1)
    u = np.maximum(0.0, np.log(n / 2.0 + 1.0) - np.log(ranks.astype(np.float64)))
    if float(np.sum(u)) > 1e-12:
        u = u / float(np.sum(u))
    return u - float(np.mean(u))


def _run_strict_es_stage(
    pool,
    rng: np.random.Generator,
    topo: Tuple[int, int, int],
    init_theta: np.ndarray,
    plast_mask: np.ndarray,
    world_idxs: Tuple[int, ...],
    gens: int,
    pop_size: int,
    n_stacks: int,
    sigma_hi: float,
    sigma_lo: float,
    lr: float,
    seed_offset: int,
    tag: str,
    t0: float,
) -> Tuple[np.ndarray, float, int, int, int]:
    """
    Strictly identical block-sparse multi-scale heavy-tail rank-NES stage across all arms.
    All antithetic pairs (normal 1.0x, medium-bold 2.5x, bold block-sparse 5.0x) contribute to the
    centered log-rank gradient weighted by `1 / scales` and `plast_mask`.
    Returns `(best_theta, best_score, best_nok, pop_rollouts, actual_stage_rollouts)` with EVERY rollout counted!
    """
    th = init_theta.copy()
    n_params = int(th.size)
    half_pop = pop_size // 2
    n_med = max(2, half_pop // 5)
    n_bold = max(2, half_pop // 5)
    frag_local = [i for i, wi in enumerate(world_idxs) if wi in _FRAGILE_WIS]
    n_w = len(world_idxs)

    def _stage_rank(ev_res) -> Tuple[int, int, float]:
        sc_m, _, nok_m, oks_m, _, _ = ev_res
        f_ok = sum(1 for sk in range(n_stacks) for li in frag_local if oks_m[sk * n_w + li])
        return (nok_m + f_ok, nok_m, float(sc_m))

    b_eval0 = pool.map(_eval_candidate, [(topo, th, world_idxs, 0, n_stacks)])[0]
    actual_rollouts = int(b_eval0[5])
    pop_rollouts = 0
    b_rk = _stage_rank(b_eval0)
    b_th = th.copy()
    m_a, v_a = np.zeros_like(th), np.zeros_like(th)

    for gen in range(1, gens + 1):
        sigma = sigma_hi - (sigma_hi - sigma_lo) * ((gen - 1) / max(gens - 1, 1))
        eps = rng.normal(0.0, 1.0, size=(half_pop, n_params))
        scales = np.ones(half_pop, dtype=np.float64)
        scales[half_pop - n_med - n_bold : half_pop - n_bold] = 2.5
        scales[half_pop - n_bold :] = 5.0
        # Architecture-agnostic 1/3-block sparse masking on bold pairs (identical across ALL arms!)
        for k in range(half_pop - n_med - n_bold, half_pop):
            if k >= half_pop - n_bold or (k % 2 == 0):
                blk = int(rng.integers(0, 3))
                lo = (blk * n_params) // 3
                hi = ((blk + 1) * n_params) // 3
                bmask = np.zeros(n_params, dtype=np.float64)
                bmask[lo:hi] = 1.0
                eps[k] *= bmask

        cands = []
        for k in range(half_pop):
            step_vec = (sigma * scales[k]) * plast_mask * eps[k]
            cands.append((topo, th + step_vec, world_idxs, seed_offset + gen, n_stacks))
            cands.append((topo, th - step_vec, world_idxs, seed_offset + gen, n_stacks))
        res_es = pool.map(_eval_candidate, cands)
        gen_pop_r = int(sum(r[5] for r in res_es))
        pop_rollouts += gen_pop_r
        actual_rollouts += gen_pop_r

        if frag_local:
            scores = np.asarray([
                r[0] + 0.30 * float(np.mean([r[1][sk * n_w + li] for sk in range(n_stacks) for li in frag_local]))
                for r in res_es
            ], dtype=np.float64)
        else:
            scores = np.asarray([r[0] for r in res_es], dtype=np.float64)

        # Always recheck exactly 3 elite candidates (fixed count -> zero rollout variance across arms!)
        order_sc = list(np.argsort(-scores))
        best_nok_idx = int(np.argmax([r[2] for r in res_es]))
        top3 = [int(order_sc[0]), int(order_sc[1])]
        top3.append(best_nok_idx if best_nok_idx not in top3 else int(order_sc[2]))
        top_checks = pool.map(_eval_candidate, [(topo, cands[i][1], world_idxs, 0, n_stacks) for i in top3])
        for idx_c, chk in zip(top3, top_checks):
            actual_rollouts += int(chk[5])
            rk_c = _stage_rank(chk)
            if rk_c > b_rk:
                b_rk = rk_c
                b_th = cands[idx_c][1].copy()

        # Centered log-rank gradient across ALL pairs weighted by `1 / scales` and `plast_mask`
        u_util = _nes_rank_utilities(scores)
        u_diff = u_util[0::2] - u_util[1::2]
        grad = ((u_diff / scales)[:, None] * eps).mean(axis=0) / max(sigma, 1e-6)
        grad = grad * plast_mask
        m_a = 0.88 * m_a + 0.12 * grad
        v_a = 0.995 * v_a + 0.005 * (grad * grad)
        th = th + lr * (m_a / (1.0 - 0.88 ** gen)) / (np.sqrt(v_a / (1.0 - 0.995 ** gen)) + 1e-8)
        th = 0.85 * th + 0.15 * b_th

        if gen == gens or gen == max(1, gens // 2):
            chk_cur = pool.map(_eval_candidate, [(topo, th, world_idxs, 0, n_stacks)])[0]
            actual_rollouts += int(chk_cur[5])
            if _stage_rank(chk_cur) > b_rk:
                b_rk = _stage_rank(chk_cur)
                b_th = th.copy()
            print(
                f"    [{tag} {gen:2d}/{gens} | {time.perf_counter()-t0:5.1f}s] "
                f"best={b_rk[1]:2d}/{n_w*n_stacks} (sc={b_rk[2]:.3f}) act_r={actual_rollouts}",
                flush=True,
            )

    return b_th, float(b_rk[2]), int(b_rk[1]), pop_rollouts, actual_rollouts


def _verify_growth_zero_shock_readonly(
    env: V3SensoryArenaEnv,
    stack0_objs,
    specs: List[V3WorldSpec],
    probe_seqs: List[np.ndarray],
    pre_topo: Tuple[int, int, int],
    pre_theta: np.ndarray,
    op: GrowthOperator,
    stage_id: int,
    train_seed: int,
) -> Dict[str, object]:
    """
    Strictly read-only post-stage Ban 6d (`<= 1e-6`) + 1st-wakeup fragile episode zero-shock check
    on fresh agent clones (NEVER modifies training weights or training rollout ledger!).
    """
    j0, jn0, b0, tw0 = stack0_objs
    c_pre = DevelopmentalNeuromodCore(*pre_topo).eval()
    c_pre.set_flat_params(pre_theta)
    ag_chk = DevelopmentalPlasticityV3Agent(j0, jn0, b0, tw0, c_pre, V3Config(use_wake_sleep=False), seed=train_seed)
    frag_sp = specs[1]
    mf = mujoco.MjModel.from_xml_string(build_v3_mjcf(frag_sp))
    df = mujoco.MjData(mf)

    ag_chk.reset_episode()
    out_pre = env.rollout_spec(frag_sp, mf, df, ag_chk.act, np.random.default_rng(train_seed + 400 + stage_id), on_step_feedback=ag_chk.on_step_feedback)
    _, max_delta = ag_chk.sleep_morphogenesis(op, probe_seqs, {"stage_id": stage_id, "split_branch_idx": pre_topo[0] - 1})
    ag_chk.reset_episode()
    out_post = env.rollout_spec(frag_sp, mf, df, ag_chk.act, np.random.default_rng(train_seed + 400 + stage_id), on_step_feedback=ag_chk.on_step_feedback)
    return {
        "ban6d_max_action_delta": max_delta,
        "wakeup_1st_ep_pre": {"success": bool(out_pre.success), "damaged": bool(out_pre.damaged), "pk_cf": round(float(out_pre.peak_contact_force), 4)},
        "wakeup_1st_ep_post": {"success": bool(out_post.success), "damaged": bool(out_post.damaged), "pk_cf": round(float(out_post.peak_contact_force), 4)},
        "wakeup_fragile_dmg_delta": float(out_post.damaged) - float(out_pre.damaged),
        "verification_rollouts": 2,
    }


def _train_single_arm_strict(
    arm_name: str,
    init_topo: Tuple[int, int, int],
    growth_plan: List[Optional[GrowthOperator]],
    use_stiffness: bool,
    pool,
    stack0_objs,
    specs: List[V3WorldSpec],
    probe_seqs: List[np.ndarray],
    train_seed: int,
    t0_global: float,
    out_dir: pathlib.Path,
) -> Dict[str, object]:
    t_arm = time.perf_counter()
    torch.manual_seed(train_seed + 55)
    core = DevelopmentalNeuromodCore(*init_topo).eval()
    rng = np.random.default_rng(train_seed + 888)
    theta = core.get_flat_params()
    plast_mask = np.ones_like(theta)
    total_pop_r = 0
    total_actual_r = 0
    total_actual_flops = 0
    verif_rollouts = 0
    growth_events: List[Dict[str, object]] = []
    milestones: List[Dict[str, object]] = []
    verif_env = V3SensoryArenaEnv(seed=train_seed, horizon=90)

    print(f"\n=== [Seed {train_seed}] ARM: {arm_name} | init={core.topology_dict()} stiff={use_stiffness} ===", flush=True)
    for st_i, (st_name, w_idxs, gens, pop_sz) in enumerate(CURRICULUM_STAGES):
        cur_topo = (core.n_branches, core.h_fast, core.h_slow)
        # Run stage-entry congestion gate check on ALL arms identically (Stages II-IV) -> exact 0 rollout difference!
        if st_i > 0:
            pre_chk = pool.map(_eval_candidate, [(cur_topo, theta, w_idxs, 0, 1)])[0]
            gate_r = int(pre_chk[5])
            total_actual_r += gate_r
            total_actual_flops += gate_r * 90 * exact_core_flops_per_step(core)
            unres_ratio = 1.0 - (int(pre_chk[2]) / float(len(w_idxs)))
            frag_local = [i for i, wi in enumerate(w_idxs) if wi in _FRAGILE_WIS]
            frag_dmg_pre = any(pre_chk[4][li] for li in frag_local)
            op = growth_plan[st_i]
            if op is not None:
                triggered = bool((unres_ratio > 0.08) or frag_dmg_pre)
                if triggered:
                    pre_theta_snap = theta.copy()
                    pre_topo_snap = cur_topo
                    core.set_flat_params(theta)
                    grown_core, new_mask = op.apply(core, {"stage_id": st_i, "split_branch_idx": core.n_branches - 1})
                    grown_core.eval()
                    core = grown_core
                    theta = core.get_flat_params()
                    plast_mask = new_mask if use_stiffness else np.ones_like(theta)
                    v_chk = _verify_growth_zero_shock_readonly(
                        verif_env, stack0_objs, specs, probe_seqs, pre_topo_snap, pre_theta_snap, op, st_i, train_seed
                    )
                    verif_rollouts += int(v_chk["verification_rollouts"])
                    ev = {
                        "before_stage": st_name,
                        "operator": op.name,
                        "endogenous_unresolved_ratio": round(unres_ratio, 4),
                        "endogenous_fragile_dmg_pre": frag_dmg_pre,
                        "triggered": True,
                        "topology_after": core.topology_dict(),
                        **v_chk,
                    }
                    growth_events.append(ev)
                    print(
                        f"  [SLEEP GROWTH -> {st_name}] op={op.name} unres={unres_ratio:.2f} topo={ev['topology_after']} "
                        f"Ban6d={ev['ban6d_max_action_delta']:.2e} wake_dmg_delta={ev['wakeup_fragile_dmg_delta']:+.1f}",
                        flush=True,
                    )
                else:
                    growth_events.append({
                        "before_stage": st_name, "operator": op.name,
                        "endogenous_unresolved_ratio": round(unres_ratio, 4), "triggered": False,
                    })

        # Strictly identical optimizer hyperparams across ALL 7 arms (sig_hi=0.095, sig_lo=0.022, lr=0.022)!
        cur_topo = (core.n_branches, core.h_fast, core.h_slow)
        theta, _, _, pop_r, act_r = _run_strict_es_stage(
            pool, rng, cur_topo, theta, plast_mask, w_idxs,
            gens=gens, pop_size=pop_sz, n_stacks=1,
            sigma_hi=0.095, sigma_lo=0.022, lr=0.022,
            seed_offset=100 * (st_i + 1), tag=f"s{train_seed}:{arm_name}:{st_name}", t0=t0_global,
        )
        core.set_flat_params(theta)
        total_pop_r += pop_r
        total_actual_r += act_r
        total_actual_flops += act_r * 90 * exact_core_flops_per_step(core)

        m12 = _eval_full_12(pool, cur_topo, theta, n_stacks=1, seeds=(0, 1))
        total_actual_r += int(m12["rollouts"])
        total_actual_flops += int(m12["rollouts"]) * 90 * exact_core_flops_per_step(core)
        milestones.append({
            "stage": st_name,
            "cum_pop_rollouts": total_pop_r,
            "cum_actual_rollouts": total_actual_r,
            "cum_exact_core_flops": total_actual_flops,
            "topology": core.topology_dict(),
            "all12_s0_ok": m12["n_ok"], "all12_s0_max": m12["max_ok"],
            "all12_s0_score": round(m12["mean_score"], 4),
            "frag_ok": m12["frag_ok"], "frag_tot": m12["frag_tot"],
        })

    # Stage 5: 4-Stack Cross-Seed Polish (identical hyperparams across ALL arms!)
    cur_topo = (core.n_branches, core.h_fast, core.h_slow)
    polish_mask = np.maximum(plast_mask, 0.50) if (use_stiffness and any(g is not None for g in growth_plan)) else np.ones_like(theta)
    theta, _, _, pop_p, act_p = _run_strict_es_stage(
        pool, rng, cur_topo, theta, polish_mask, tuple(range(12)),
        gens=POLISH_GENS, pop_size=POLISH_POP, n_stacks=4,
        sigma_hi=0.045, sigma_lo=0.014, lr=0.016,
        seed_offset=900, tag=f"s{train_seed}:{arm_name}:Polish4S", t0=t0_global,
    )
    core.set_flat_params(theta)
    total_pop_r += pop_p
    total_actual_r += act_p
    total_actual_flops += act_p * 90 * exact_core_flops_per_step(core)

    fin_s0 = _eval_full_12(pool, cur_topo, theta, n_stacks=1, seeds=(0,))
    fin_4s = _eval_full_12(pool, cur_topo, theta, n_stacks=4, seeds=(0,))
    fin_r = int(fin_s0["rollouts"]) + int(fin_4s["rollouts"])
    total_actual_r += fin_r
    total_actual_flops += fin_r * 90 * exact_core_flops_per_step(core)

    ckpt_path = out_dir / f"v3b_s{train_seed}_{arm_name}.pt"
    arm_meta = {
        "train_seed": int(train_seed),
        "arm_name": arm_name,
        "use_stiffness": bool(use_stiffness),
        "init_topology": {"n_branches": init_topo[0], "h_fast": init_topo[1], "h_slow": init_topo[2]},
        "final_topology": core.topology_dict(),
        "exact_core_flops_per_step_final": exact_core_flops_per_step(core),
        "pop_train_rollouts": int(total_pop_r),
        "actual_total_train_rollouts": int(total_actual_r),
        "verification_rollouts_separate": int(verif_rollouts),
        "total_actual_core_flops": int(total_actual_flops),
        "best_n_ok_stack0": int(fin_s0["n_ok"]),
        "best_s0_solved_worlds": [specs[i].name for i, o in enumerate(fin_s0["oks_s0"]) if o],
        "best_s0_failed_worlds": [specs[i].name for i, o in enumerate(fin_s0["oks_s0"]) if not o],
        "best_n_ok_4stack": int(fin_4s["n_ok"]),
        "best_fragile_ok_4stack": int(fin_4s["frag_ok"]),
        "best_outcome_score_s0": round(float(fin_s0["mean_score"]), 4),
        "best_outcome_score_4stack": round(float(fin_4s["mean_score"]), 4),
        "growth_events": growth_events,
        "milestones": milestones,
        "train_time_sec": round(time.perf_counter() - t_arm, 2),
    }
    torch.save({
        "train_seed": int(train_seed),
        "arm_name": arm_name,
        "topology": core.topology_dict(),
        "neuromod_state_dict": core.state_dict(),
        "arm_meta": arm_meta,
    }, ckpt_path)
    print(
        f"Saved {ckpt_path.name} | s0={fin_s0['n_ok']}/12 4s={fin_4s['n_ok']}/48 frag={fin_4s['frag_ok']}/8 "
        f"sc4s={fin_4s['mean_score']:.3f} act_r={total_actual_r} flops={total_actual_flops/1e9:.3f}G ({arm_meta['train_time_sec']:.1f}s)",
        flush=True,
    )
    return arm_meta


def train_phase6a_bis(train_seeds: Tuple[int, ...] = (9200, 9300)) -> Dict[str, object]:
    t0 = time.perf_counter()
    out_dir = pathlib.Path("results/developmental_v3/phase6a_bis")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = min(24, max(1, mp.cpu_count()))

    arm_configs = [
        ("Fixed_Infant", (1, 7, 0), [None, None, None, None], False),
        ("Fixed_Dense_Day0", (1, 24, 0), [None, None, None, None], False),
        ("Fixed_Expanded_Day0", (3, 7, 8), [None, None, None, None], False),
        ("DevGrow_WidthMitosis", (1, 7, 0), [None, WidthMitosisOperator(0.22), WidthMitosisOperator(0.22), WidthMitosisOperator(0.22)], True),
        ("DevGrow_DepthStack", (1, 7, 0), [None, SlowHierarchyStackOperator(6, 0.22, 101), SlowHierarchyStackOperator(6, 0.22, 202), SlowHierarchyStackOperator(6, 0.22, 303)], True),
        ("DevGrow_Hybrid_NoStiff", (1, 7, 0), [None, WidthMitosisOperator(1.0), SlowHierarchyStackOperator(8, 1.0, 404), WidthMitosisOperator(1.0)], False),
        ("DevGrow_Hybrid", (1, 7, 0), [None, WidthMitosisOperator(0.22), SlowHierarchyStackOperator(8, 0.22, 404), WidthMitosisOperator(0.22)], True),
    ]

    by_seed: Dict[str, object] = {}
    all_rollout_counts: List[int] = []

    for tr_seed in train_seeds:
        stack_sds = []
        stack0_objs = None
        lat_stats_all = []
        for k in range(4):
            env_k = V3SensoryArenaEnv(seed=tr_seed + k, horizon=90)
            j_k, jn_k, b_k, tw_k, ls_k = train_v3_nominal_latent_stack(env_k, seed=tr_seed + k)
            stack_sds.append((j_k.state_dict(), jn_k.state_dict(), b_k.state_dict(), tw_k.state_dict()))
            if k == 0:
                stack0_objs = (j_k, jn_k, b_k, tw_k)
            lat_stats_all.append(ls_k)
        specs = build_v3b_training_worlds(train_seed=tr_seed)

        probe_env = V3SensoryArenaEnv(seed=tr_seed, horizon=30)
        probe_seqs = []
        for wi in (1, 3, 7, 8, 10, 11):
            m = mujoco.MjModel.from_xml_string(build_v3_mjcf(specs[wi]))
            d = mujoco.MjData(m)
            out = probe_env.rollout_spec(specs[wi], m, d, lambda o: np.array([0.0, 0.0, -0.2, 0.2]), np.random.default_rng(wi + 77))
            probe_seqs.append(out.obs_seq)

        seed_arms: Dict[str, Dict[str, object]] = {}
        with mp.Pool(processes=n_workers, initializer=_init_worker, initargs=(tr_seed, stack_sds, specs)) as pool:
            for arm_name, init_topo, gplan, use_stiff in arm_configs:
                res = _train_single_arm_strict(
                    arm_name, init_topo, gplan, use_stiff, pool, stack0_objs, specs, probe_seqs, tr_seed, t0, out_dir
                )
                seed_arms[arm_name] = res
                all_rollout_counts.append(int(res["actual_total_train_rollouts"]))

        spec_lines = [
            f"{sp.name}:{sp.task_family}:{sp.cup_mass:.3f}:{sp.cup_friction:.3f}:{sp.cup_com_offset}:"
            f"{sp.drawer_damping:.2f}:{sp.drawer_frictionloss:.2f}:{sp.latch_mode}:{sp.socket_offset}:{sp.damage_force_limit:.2f}:"
            f"{tuple(round(x, 4) for x in sp.obj_rgba)}:{tuple(round(x, 4) for x in sp.table_rgba)}:{sp.clutter_seed}"
            for sp in specs
        ]
        by_seed[str(tr_seed)] = {
            "train_seed": int(tr_seed),
            "train_latent_stack_seeds": [int(tr_seed + k) for k in range(4)],
            "world_specs_sha256": hashlib.sha256("\n".join(spec_lines).encode()).hexdigest(),
            "nominal_latent_stats_all": lat_stats_all,
            "arms": seed_arms,
        }

    # STRICT ASSERTION: ZERO-DIFFERENCE total training rollout count across EVERY arm & EVERY seed!
    assert len(set(all_rollout_counts)) == 1, f"STRICT ZERO-DIFF ISO-INTERACTION VIOLATED: {all_rollout_counts}"
    exact_rollouts = int(all_rollout_counts[0])

    prov = {
        "tag": "Phase6A_Bis_V3b_StrictZeroDiffIso_EqualOptim_MultiSeed_7Arm",
        "train_seeds": list(train_seeds),
        "exact_actual_train_rollouts_per_arm": exact_rollouts,
        "rollout_difference_across_all_arms": 0,
        "identical_sig_hi_lo_lr_all_arms": {"sig_hi": 0.095, "sig_lo": 0.022, "lr": 0.022, "polish_sig_hi": 0.045, "polish_sig_lo": 0.014, "polish_lr": 0.016},
        "uses_offline_mse_distillation": False,
        "uses_task_cue": False,
        "uses_damaged_t_callback": False,
        "uses_geom_name_whitelist": False,
        "by_train_seed": by_seed,
        "total_train_time_sec": round(time.perf_counter() - t0, 2),
        "torch_version": str(torch.__version__),
        "torch_num_threads": int(torch.get_num_threads()),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    prov_path = out_dir / "v3b_training_provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 6A-BIS COMPLETE ({prov['total_train_time_sec']:.1f}s) | EXACT ZERO-DIFF ROLLOUTS = {exact_rollouts} ===")
    for an, _, _, _ in arm_configs:
        s4s = [by_seed[str(s)]["arms"][an]["best_n_ok_4stack"] for s in train_seeds]
        f4s = [by_seed[str(s)]["arms"][an]["best_fragile_ok_4stack"] for s in train_seeds]
        flp = [by_seed[str(s)]["arms"][an]["total_actual_core_flops"] / 1e9 for s in train_seeds]
        print(f"  {an:24s}: 4s={s4s} (mean={np.mean(s4s):.1f}/48) frag={f4s} flops={np.mean(flp):.3f}G")
    print(f"Saved -> {prov_path}")
    return prov


if __name__ == "__main__":
    train_phase6a_bis()
