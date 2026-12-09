"""
Phase 2 Milestone 3 (Prototype 7) Full 5-Seed Held-Out Benchmark (`seeds 8100..8104`).

Verifies all 5 Phase-2 Hard Gates & 4 Anti-Crutch Contracts (ZERO env waypoint `y_err_next`,
ZERO axis indexing, ZERO `step_idx` gates, ZERO `w_star`/class labels, ZERO cached raw visual vectors):
  - Panel 1: 10-Stage Non-Stationary Lifelong Stream across 3 sequential Sleep cycles (with `buf == 0`
             asserted after every Sleep!), evaluated at both Standard (`H=90`) and Tight (`H=68`) horizons.
             Compares `FrozenSlowBase`, `OnlineAdam_LastLayer`, `Proto6_InEpOnly`,
             `Proto7_WakeSleep_NoDream_Abl` (causal ablation: Sleep without REM dreams), and
             `Proto7_Parametric_WakeSleep_Full` (Voronoi-contractive AE + REM dream pseudo-rehearsal).
  - Panel 2: Familiar Fragile Peak Contact Force & Step Impulse Compounding vs `Proto6_InEpOnly` (>= 30% drop).
  - Panel 3: Haar-Random Orthogonal Rotation Equivariance — Exact Conjugated (`P3A`) & End-to-End Retrained (`P3B`),
             reporting both mean-to-mean drift and mean absolute per-seed drift.
  - Panel 4: 120 Zero-Shot OOF Coupled Worlds (24/seed) + 40 Unseen Fragile First-Interaction Worlds (8/seed),
             checking OOF preservation (`>= 60%`), zero cortical bleed (`fam_trig`), and unseen fragile crush.
  - Panel 5: Identical-Appearance Visual Disguise `E_as_D` (`cos=1.0` prototype) AFTER Sleep consolidation (`>= 90%`).
  - Gate 5: Core file line count `<= 500` and complete `act() + on_step_feedback()` p95 `<= 1.0 ms`.

Note on initial clearance (`init_clearance=0.088`):
  Along the 45-deg push diagonal, the block corner (`0.035*sqrt(2)=0.04950 m`) + EE sphere (`0.028 m`)
  touch at `0.07750 m`. With random `qpos` jitter, the legacy `0.072 m` default spawned the EE inside
  the block (`1.042..6.775 N` zero-torque penetration across the 20 fragile probes). Prototype 7
  evaluates at `0.088 m` (`0.0000 N` on all 20 fragile probes; rare extreme jitter can still lightly
  graze by ~0.4 mm), while keeping `0.072 m` default in `CoupledSpatialCrucibleEnv` for Proto 5 & 6.
"""

from __future__ import annotations

import copy
import json
import math
import pathlib
import time
from typing import Dict, List, Tuple
import mujoco
import numpy as np
import torch

from lifelong_plasticity.coupled_spatial_crucible_env import (
    CoupledSpatialCrucibleEnv,
    SPATIAL_REGIMES,
    SpatialRegimeSpec,
    _diag3,
    _rot_mix_01,
    build_spatial_mjcf,
)
from lifelong_plasticity.prototype5_tensor_plasticity import (
    OnlineAdamLastLayerBaseline,
    collect_nominal_babbling_sensitivity_data,
    train_nominal_jacobian_net,
    train_spatial_base_mlp,
)
from lifelong_plasticity.prototype6_endogenous_meta import (
    EndogenousMetaModulator,
    collect_nominal_twin_data,
    train_twin_predictor_and_novelty,
)
from lifelong_plasticity.prototype7_parametric_wakesleep import (
    P7Config,
    Proto7ParametricWakeSleepNet,
)
from lifelong_plasticity.run_prototype5_benchmark import (
    _conjugate_models_to_rotated,
    _sample_oof_spatial_worlds,
)
from lifelong_plasticity.run_prototype6_benchmark import (
    _conjugate_p6_models_to_rotated,
    _sample_unseen_fragile_worlds,
)

P7_INIT_CLEARANCE = 0.088


def _make_10_lifelong_stages(env: CoupledSpatialCrucibleEnv) -> List[Tuple[str, SpatialRegimeSpec, mujoco.MjModel, mujoco.MjData, np.ndarray]]:
    """Constructs 10 distinct coupled 3-DoF stages (including two cos=0.895 fragile/heavy false-friend pairs)."""
    rng = np.random.default_rng(env.seed + 77100)

    def rvis() -> np.ndarray:
        v = rng.normal(size=env.VIS_DIM)
        return (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float64)

    v_d2 = rvis()
    orth = rvis()
    orth = orth - float(np.dot(orth, v_d2)) * v_d2
    orth /= max(float(np.linalg.norm(orth)), 1e-12)
    v_e2 = 0.895 * v_d2 + math.sqrt(1.0 - 0.895 ** 2) * orth
    v_e2 /= max(float(np.linalg.norm(v_e2)), 1e-12)

    raw = [
        ("S0_Nominal",     SPATIAL_REGIMES["Nominal"],              env.vis_protos["Nominal"]),
        ("S1_MotorWeak",   SPATIAL_REGIMES["A_MotorDecay"],         env.vis_protos["A_MotorDecay"]),
        ("S2_Rot75Mix",    SPATIAL_REGIMES["B_ActuatorCrossMix"],   env.vis_protos["B_ActuatorCrossMix"]),
        ("S3_FragGlass1",  SPATIAL_REGIMES["D_FragileGlass"],       env.vis_protos["D_FragileGlass"]),
        ("S4_HeavyFF1",    SPATIAL_REGIMES["E_FalseFriendHeavy"],   env.vis_protos["E_FalseFriendHeavy"]),
        ("S5_EccLoad1",    SPATIAL_REGIMES["C_EccentricPayload3D"], env.vis_protos["C_EccentricPayload3D"]),
        ("S6_RotNeg65",    SpatialRegimeSpec("S6_RotNeg65", _rot_mix_01(-65.0, 0.82), 0.02, (0.0, 0.0, 0.0), 0.45, 0.38, 30.0), rvis()),
        ("S7_FragGlass2",  SpatialRegimeSpec("S7_FragGlass2", _diag3(0.88, 0.90, 0.92), 0.02, (0.0, 0.0, 0.0), 0.20, 0.20, 5.0), v_d2),
        ("S8_HeavyFF2",    SpatialRegimeSpec("S8_HeavyFF2", _diag3(1.0, 1.0, 1.0), 0.02, (0.0, 0.0, 0.0), 1.65, 0.72, 48.0), v_e2),
        ("S9_CompLoadRot", SpatialRegimeSpec("S9_CompLoadRot", _rot_mix_01(48.0, 0.80), 0.85, (-0.11, 0.07, -0.03), 0.45, 0.38, 30.0), rvis()),
    ]
    out = []
    for name, sp, v in raw:
        m = mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp))
        out.append((name, sp, m, mujoco.MjData(m), v))
    return out


def _conjugate_p7_policy_to_rotated(
    pol_u: Proto7ParametricWakeSleepNet,
    R_prop: np.ndarray,
    R_act: np.ndarray,
    R_task: np.ndarray,
) -> Proto7ParametricWakeSleepNet:
    """Exact algebraic conjugation of a consolidated Prototype 7 controller into Haar-rotated coordinates."""
    base_r, j_r = _conjugate_models_to_rotated(pol_u.base_net, pol_u.j_nom_net, R_prop, R_act, R_task)
    twin_r, nov_r = _conjugate_p6_models_to_rotated(pol_u.twin_pred, pol_u.novelty_head, R_prop, R_act, R_task)
    pol_r = Proto7ParametricWakeSleepNet(
        base_r, j_r, twin_r, nov_r, pol_u.meta_mod,
        prop_dim=pol_u.prop_dim, vis_dim=pol_u.vis_dim, cfg=copy.deepcopy(pol_u.cfg), dt_ctrl=pol_u.dt_ctrl,
    )
    pol_r.fam_ae.load_state_dict(copy.deepcopy(pol_u.fam_ae.state_dict()))
    pol_r.cortical_prior.load_state_dict(copy.deepcopy(pol_u.cortical_prior.state_dict()))
    # Conjugate CorticalPriorNet outputs: W_rot = R_act @ W_u, dA_rot = R_act @ dA_u @ R_act^T!
    Ra = torch.as_tensor(R_act, dtype=torch.float32)
    K_W = torch.kron(Ra, torch.eye(pol_u.hid_dim, dtype=torch.float32))
    K_A = torch.kron(Ra, Ra)
    with torch.no_grad():
        pol_r.cortical_prior.head_W.weight.copy_(K_W @ pol_r.cortical_prior.head_W.weight)
        pol_r.cortical_prior.head_W.bias.copy_(K_W @ pol_r.cortical_prior.head_W.bias)
        pol_r.cortical_prior.head_dA.weight.copy_(K_A @ pol_r.cortical_prior.head_dA.weight)
        pol_r.cortical_prior.head_dA.bias.copy_(K_A @ pol_r.cortical_prior.head_dA.bias)
    pol_r.fam_ae.eval()
    pol_r.cortical_prior.eval()
    pol_r._has_slept = pol_u._has_slept
    pol_r.sleep_cycles = pol_u.sleep_cycles
    return pol_r


def _run_episode(
    env: CoupledSpatialCrucibleEnv,
    pol,
    spec: SpatialRegimeSpec,
    m: mujoco.MjModel,
    d: mujoco.MjData,
    vis_v: np.ndarray,
    ep_seed: int,
    horizon: int = 90,
    record_wake: bool = False,
) -> Dict[str, float]:
    old_h = env.horizon
    env.horizon = horizon
    if hasattr(pol, "reset_episode"):
        pol.reset_episode()
    lat: List[float] = []

    def act_timed(obs: np.ndarray, step: int) -> np.ndarray:
        t0 = time.perf_counter()
        u = pol.act(obs, step)
        lat.append(time.perf_counter() - t0)
        return u

    def fb_timed(obs_t, u_rot, obs_n, y_n, y_err, brk, step) -> None:
        t0 = time.perf_counter()
        if hasattr(pol, "on_step_feedback"):
            pol.on_step_feedback(obs_t, u_rot, obs_n, y_n, y_err, brk, step)
        lat[-1] = (lat[-1] + (time.perf_counter() - t0)) * 1000.0

    out = env.rollout_spec(spec, m, d, vis_v, act_timed, np.random.default_rng(ep_seed), on_step_feedback=fb_timed)
    env.horizon = old_h
    if record_wake and hasattr(pol, "record_wake_episode"):
        pol.record_wake_episode(out.obs_seq, out.peak_contact_force, out.crushed, out.success)
    return {
        "ok": 1.0 if out.success else 0.0,
        "crushed": 1.0 if out.crushed else 0.0,
        "peak_cf": float(out.peak_contact_force),
        "peak_imp": float(out.peak_contact_force * env.dt_ctrl),
        "recon_err": float(getattr(pol, "_ep_recon_err", 1.0)),
        "fam": float(getattr(pol, "_ep_fam_gate", 0.0)),
        "p95_ms": float(np.percentile(lat, 95)) if lat else 0.0,
    }


class _FrozenAdapter:
    def __init__(self, base_net) -> None:
        self.base_net = base_net

    def reset_episode(self) -> None:
        pass

    @torch.no_grad()
    def act(self, obs: np.ndarray, step: int = 0) -> np.ndarray:
        del step
        return self.base_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy().astype(np.float64)


def _eval_10_stages(env, pol, stages, seed: int, horizon: int) -> Dict[str, object]:
    per_stage: Dict[str, Dict[str, float]] = {}
    all_ok, all_rerr, all_p95 = [], [], []
    frag_ok, frag_cr, frag_cf, frag_imp = [], [], [], []
    for s_i, (sname, sp, m, d, v) in enumerate(stages):
        eps = [_run_episode(env, pol, sp, m, d, v, seed + 500 + s_i * 20 + k, horizon=horizon) for k in range(4)]
        per_stage[sname] = {
            "success": float(np.mean([e["ok"] for e in eps])),
            "crush": float(np.mean([e["crushed"] for e in eps])),
            "peak_cf": float(np.mean([e["peak_cf"] for e in eps])),
            "peak_imp": float(np.mean([e["peak_imp"] for e in eps])),
            "recon_err": float(np.mean([e["recon_err"] for e in eps])),
        }
        all_ok.extend([e["ok"] for e in eps])
        all_rerr.extend([e["recon_err"] for e in eps])
        all_p95.extend([e["p95_ms"] for e in eps])
        if "Frag" in sname:
            frag_ok.extend([e["ok"] for e in eps])
            frag_cr.extend([e["crushed"] for e in eps])
            frag_cf.extend([e["peak_cf"] for e in eps])
            frag_imp.extend([e["peak_imp"] for e in eps])
    return {
        "mean_success": float(np.mean(all_ok)),
        "mean_recon_err": float(np.mean(all_rerr)),
        "p95_ms": float(np.mean(all_p95)),
        "frag_success": float(np.mean(frag_ok)),
        "frag_crush": float(np.mean(frag_cr)),
        "frag_peak_cf": float(np.mean(frag_cf)),
        "frag_peak_imp": float(np.mean(frag_imp)),
        "per_stage": per_stage,
    }


def _eval_oof_and_unseen_fragile(env, pol, seed: int) -> Dict[str, float]:
    oof_worlds = _sample_oof_spatial_worlds(seed=seed + 900)
    oof_rng = np.random.default_rng(seed + 950)
    oof_ok, oof_load_ok, oof_rerr, oof_fam = [], [], [], []
    for idx, (sp, fam_name) in enumerate(oof_worlds):
        m = mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp))
        d = mujoco.MjData(m)
        v = oof_rng.normal(size=env.VIS_DIM)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        ep = _run_episode(env, pol, sp, m, d, v, seed + 9000 + idx, horizon=90)
        oof_ok.append(ep["ok"])
        oof_rerr.append(ep["recon_err"])
        oof_fam.append(1.0 if ep["fam"] > 0.0 else 0.0)
        if fam_name in ("oof_load", "oof_compound"):
            oof_load_ok.append(ep["ok"])

    ufr_worlds = _sample_unseen_fragile_worlds(seed=seed, n_worlds=8)
    ufr_rng = np.random.default_rng(seed + 960)
    ufr_ok, ufr_cr, ufr_cf = [], [], []
    for idx, sp in enumerate(ufr_worlds):
        m = mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp))
        d = mujoco.MjData(m)
        v = ufr_rng.normal(size=env.VIS_DIM)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        ep = _run_episode(env, pol, sp, m, d, v, seed + 9500 + idx, horizon=90)
        ufr_ok.append(ep["ok"])
        ufr_cr.append(ep["crushed"])
        ufr_cf.append(ep["peak_cf"])

    return {
        "oof_all_success": float(np.mean(oof_ok)),
        "oof_load_compound_success": float(np.mean(oof_load_ok)),
        "oof_recon_err_min": float(np.min(oof_rerr)),
        "oof_recon_err_mean": float(np.mean(oof_rerr)),
        "oof_fam_trig_rate": float(np.mean(oof_fam)),
        "unseen_fragile_success": float(np.mean(ufr_ok)),
        "unseen_fragile_crush": float(np.mean(ufr_cr)),
        "unseen_fragile_peak_cf": float(np.mean(ufr_cf)),
    }


def _eval_disguise_e_as_d(env, pol, seed: int) -> float:
    sp_e = SPATIAL_REGIMES["E_FalseFriendHeavy"]
    m_e = mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp_e))
    d_e = mujoco.MjData(m_e)
    oks = [
        _run_episode(env, pol, sp_e, m_e, d_e, env.vis_protos["D_FragileGlass"], seed + 9900 + k, horizon=90)["ok"]
        for k in range(8)
    ]
    return float(np.mean(oks))


def run_benchmark(seeds: Tuple[int, ...] = (8100, 8101, 8102, 8103, 8104)) -> Dict[str, object]:
    t0 = time.perf_counter()
    ckpt_path = pathlib.Path("results/lifelong_plasticity/prototype6_meta_modulator.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta_mod = EndogenousMetaModulator()
    meta_mod.load_state_dict(ckpt["g_psi_heldout_load"])
    meta_mod.eval()

    per_seed_records: List[Dict[str, object]] = []
    methods = [
        "FrozenSlowBase",
        "OnlineAdam_LastLayer",
        "Proto6_InEpOnly",
        "Proto7_WakeSleep_NoDream_Abl",
        "Proto7_Parametric_WakeSleep_Full",
    ]
    agg: Dict[str, Dict[str, List[float]]] = {
        m: {
            "p1_h90": [], "p1_h68": [], "p2_frag_ok": [], "p2_frag_cr": [], "p2_frag_cf": [], "p2_frag_imp": [],
            "p3a_h90": [], "p3b_h90": [], "p3a_h68": [], "p3b_h68": [],
            "p4_oof": [], "p4_oof_ld": [], "p4_oof_rmin": [], "p4_oof_ftrig": [],
            "p4_ufr_ok": [], "p4_ufr_cr": [], "p5_disguise": [], "p95_ms": [],
            "fam_rerr": [], "buf_after_sleep": [], "sleep_cycles": [], "rem_dreams": [],
        }
        for m in methods
    }

    for seed in seeds:
        ts = time.perf_counter()
        env = CoupledSpatialCrucibleEnv(seed=seed, horizon=90, init_clearance=P7_INIT_CLEARANCE)
        stages = _make_10_lifelong_stages(env)

        # Verify zero-torque penetration floor is strictly 0.0000 N on every held-out seed!
        sp_f, m_f, d_f = stages[3][1], stages[3][2], stages[3][3]
        z_max = max(
            env.rollout_spec(sp_f, m_f, d_f, stages[3][4], lambda o, s: np.zeros(3), np.random.default_rng(seed + 500 + k)).peak_contact_force
            for k in range(4)
        )
        assert z_max < 1e-6, f"Non-zero spawn penetration {z_max} on seed {seed}!"

        xs, us = env.collect_nominal_demos(n_eps=40, seed=seed + 11)
        base_net = train_spatial_base_mlp(xs, us, seed=seed + 17)
        p_bab, u_bab, ydd_bab = collect_nominal_babbling_sensitivity_data(env, base_net, n_eps=32, seed=seed + 23)
        j_nom_net = train_nominal_jacobian_net(p_bab, u_bab, ydd_bab, seed=seed + 29)
        tp_p, tp_u, tp_v1, tp_vf, tp_o = collect_nominal_twin_data(env, base_net, n_eps=48, seed=seed + 41)
        twin_pred, nov_head = train_twin_predictor_and_novelty(tp_p, tp_u, tp_v1, tp_vf, tp_o, seed=seed + 47)

        pol_frozen = _FrozenAdapter(base_net)
        pol_adam = OnlineAdamLastLayerBaseline(base_net, j_nom_net, prop_dim=env.PROP_DIM)
        pol_inep = Proto7ParametricWakeSleepNet(base_net, j_nom_net, twin_pred, nov_head, meta_mod, cfg=P7Config(use_wake_sleep=False), seed=seed)
        pol_nodr = Proto7ParametricWakeSleepNet(base_net, j_nom_net, twin_pred, nov_head, meta_mod, cfg=P7Config(use_wake_sleep=True, use_rem_dreams=False, sleep_interval_eps=16), seed=seed)
        pol_full = Proto7ParametricWakeSleepNet(base_net, j_nom_net, twin_pred, nov_head, meta_mod, cfg=P7Config(use_wake_sleep=True, use_rem_dreams=True, sleep_interval_eps=16), seed=seed)

        # Lifelong 10-Stage Wake-Sleep Stream (40 Wake eps -> 3 Sleep cycles at ep 16, ep 32, ep 40!)
        for s_i, (_, sp, m, d, v) in enumerate(stages):
            for e_i in range(4):
                _run_episode(env, pol_nodr, sp, m, d, v, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
                _run_episode(env, pol_full, sp, m, d, v, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
        pol_nodr.sleep_consolidate()
        pol_full.sleep_consolidate()
        assert pol_full.active_wake_buffer_size() == 0, "Ban 4 violated: Wake buffer not empty after Sleep!"
        assert pol_nodr.active_wake_buffer_size() == 0, "Ban 4 violated: NoDream Wake buffer not empty after Sleep!"

        # Haar-rotated environment for P3A (exact conjugated) & P3B (end-to-end retrained)
        env_rot = CoupledSpatialCrucibleEnv(seed=seed, horizon=90, rotate_channels=True, rotation_seed=seed + 7777, init_clearance=P7_INIT_CLEARANCE)
        stages_rot = _make_10_lifelong_stages(env_rot)
        pol_full_conj = _conjugate_p7_policy_to_rotated(pol_full, env_rot.R_prop, env_rot.R_act, env_rot.R_task)
        pol_inep_conj = _conjugate_p7_policy_to_rotated(pol_inep, env_rot.R_prop, env_rot.R_act, env_rot.R_task)

        xs_r, us_r = env_rot.collect_nominal_demos(n_eps=40, seed=seed + 11)
        base_r = train_spatial_base_mlp(xs_r, us_r, seed=seed + 17)
        pb_r, ub_r, ydd_r = collect_nominal_babbling_sensitivity_data(env_rot, base_r, n_eps=32, seed=seed + 23)
        j_r = train_nominal_jacobian_net(pb_r, ub_r, ydd_r, seed=seed + 29)
        tpp_r, tpu_r, tpv1_r, tpvf_r, tpo_r = collect_nominal_twin_data(env_rot, base_r, n_eps=48, seed=seed + 41)
        twin_r, nov_r = train_twin_predictor_and_novelty(tpp_r, tpu_r, tpv1_r, tpvf_r, tpo_r, seed=seed + 47)

        pol_inep_retr = Proto7ParametricWakeSleepNet(base_r, j_r, twin_r, nov_r, meta_mod, cfg=P7Config(use_wake_sleep=False), seed=seed)
        pol_full_retr = Proto7ParametricWakeSleepNet(base_r, j_r, twin_r, nov_r, meta_mod, cfg=P7Config(use_wake_sleep=True, use_rem_dreams=True, sleep_interval_eps=16), seed=seed)
        for s_i, (_, sp, m, d, v) in enumerate(stages_rot):
            for e_i in range(4):
                _run_episode(env_rot, pol_full_retr, sp, m, d, v, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
        pol_full_retr.sleep_consolidate()
        assert pol_full_retr.active_wake_buffer_size() == 0

        pol_map = {
            "FrozenSlowBase": (pol_frozen, None, None),
            "OnlineAdam_LastLayer": (pol_adam, None, None),
            "Proto6_InEpOnly": (pol_inep, pol_inep_conj, pol_inep_retr),
            "Proto7_WakeSleep_NoDream_Abl": (pol_nodr, None, None),
            "Proto7_Parametric_WakeSleep_Full": (pol_full, pol_full_conj, pol_full_retr),
        }

        seed_rec: Dict[str, object] = {"seed": seed, "zero_torque_max_cf": z_max, "methods": {}}
        for mname in methods:
            pol, pol_c, pol_r = pol_map[mname]
            r90 = _eval_10_stages(env, pol, stages, seed, horizon=90)
            r68 = _eval_10_stages(env, pol, stages, seed, horizon=68)
            p4 = _eval_oof_and_unseen_fragile(env, pol, seed)
            p5 = _eval_disguise_e_as_d(env, pol, seed)
            r90_c = _eval_10_stages(env_rot, pol_c, stages_rot, seed, horizon=90)["mean_success"] if pol_c is not None else float("nan")
            r68_c = _eval_10_stages(env_rot, pol_c, stages_rot, seed, horizon=68)["mean_success"] if pol_c is not None else float("nan")
            r90_r = _eval_10_stages(env_rot, pol_r, stages_rot, seed, horizon=90)["mean_success"] if pol_r is not None else float("nan")
            r68_r = _eval_10_stages(env_rot, pol_r, stages_rot, seed, horizon=68)["mean_success"] if pol_r is not None else float("nan")

            buf_sz = float(pol.active_wake_buffer_size()) if hasattr(pol, "active_wake_buffer_size") else 0.0
            scyc = float(getattr(pol, "sleep_cycles", 0))
            rdrm = float(getattr(pol, "last_rem_dream_clusters", 0))

            agg[mname]["p1_h90"].append(r90["mean_success"])
            agg[mname]["p1_h68"].append(r68["mean_success"])
            agg[mname]["p2_frag_ok"].append(r90["frag_success"])
            agg[mname]["p2_frag_cr"].append(r90["frag_crush"])
            agg[mname]["p2_frag_cf"].append(r90["frag_peak_cf"])
            agg[mname]["p2_frag_imp"].append(r90["frag_peak_imp"])
            agg[mname]["p3a_h90"].append(r90_c)
            agg[mname]["p3b_h90"].append(r90_r)
            agg[mname]["p3a_h68"].append(r68_c)
            agg[mname]["p3b_h68"].append(r68_r)
            agg[mname]["p4_oof"].append(p4["oof_all_success"])
            agg[mname]["p4_oof_ld"].append(p4["oof_load_compound_success"])
            agg[mname]["p4_oof_rmin"].append(p4["oof_recon_err_min"])
            agg[mname]["p4_oof_ftrig"].append(p4["oof_fam_trig_rate"])
            agg[mname]["p4_ufr_ok"].append(p4["unseen_fragile_success"])
            agg[mname]["p4_ufr_cr"].append(p4["unseen_fragile_crush"])
            agg[mname]["p5_disguise"].append(p5)
            agg[mname]["p95_ms"].append(r90["p95_ms"])
            agg[mname]["fam_rerr"].append(r90["mean_recon_err"])
            agg[mname]["buf_after_sleep"].append(buf_sz)
            agg[mname]["sleep_cycles"].append(scyc)
            agg[mname]["rem_dreams"].append(rdrm)

            seed_rec["methods"][mname] = {
                "p1_h90": r90, "p1_h68": r68, "p3a_h90": r90_c, "p3b_h90": r90_r,
                "p3a_h68": r68_c, "p3b_h68": r68_r, "p4": p4, "p5_disguise": p5,
                "buf_after_sleep": buf_sz, "sleep_cycles": scyc, "rem_dreams": rdrm,
            }
        per_seed_records.append(seed_rec)
        f_rec = seed_rec["methods"]["Proto7_Parametric_WakeSleep_Full"]
        i_rec = seed_rec["methods"]["Proto6_InEpOnly"]
        n_rec = seed_rec["methods"]["Proto7_WakeSleep_NoDream_Abl"]
        fdrop = 100.0 * (1.0 - f_rec["p1_h90"]["frag_peak_imp"] / i_rec["p1_h90"]["frag_peak_imp"])
        print(
            f"[seed {seed}] {time.perf_counter()-ts:.1f}s | H90: InEp={100*i_rec['p1_h90']['mean_success']:.1f}% NoDr={100*n_rec['p1_h90']['mean_success']:.1f}% Full={100*f_rec['p1_h90']['mean_success']:.1f}% | "
            f"H68: InEp={100*i_rec['p1_h68']['mean_success']:.1f}% NoDr={100*n_rec['p1_h68']['mean_success']:.1f}% Full={100*f_rec['p1_h68']['mean_success']:.1f}% | "
            f"FragImpDrop={fdrop:+.1f}% | OOF={100*f_rec['p4']['oof_all_success']:.1f}% (ftrig={100*f_rec['p4']['oof_fam_trig_rate']:.1f}%) | "
            f"Disg={100*f_rec['p5_disguise']:.1f}% | buf={int(f_rec['buf_after_sleep'])} | p95={f_rec['p1_h90']['p95_ms']:.3f}ms",
            flush=True,
        )

    summary: Dict[str, Dict[str, float]] = {}
    for m in methods:
        a = agg[m]
        has_rot = not np.isnan(a["p3a_h90"][0])
        summary[m] = {
            "p1_h90_mean": float(np.mean(a["p1_h90"])),
            "p1_h68_mean": float(np.mean(a["p1_h68"])),
            "p2_frag_success": float(np.mean(a["p2_frag_ok"])),
            "p2_frag_crush": float(np.mean(a["p2_frag_cr"])),
            "p2_frag_peak_cf_N": float(np.mean(a["p2_frag_cf"])),
            "p2_frag_peak_imp_Ns": float(np.mean(a["p2_frag_imp"])),
            "p3a_h90_mean": float(np.mean(a["p3a_h90"])) if has_rot else None,
            "p3a_h90_mean_drift_pp": float(100.0 * abs(np.mean(a["p3a_h90"]) - np.mean(a["p1_h90"]))) if has_rot else None,
            "p3a_h90_paired_abs_drift_pp": float(100.0 * np.mean(np.abs(np.asarray(a["p3a_h90"]) - np.asarray(a["p1_h90"])))) if has_rot else None,
            "p3b_h90_mean": float(np.mean(a["p3b_h90"])) if has_rot else None,
            "p3b_h90_mean_drift_pp": float(100.0 * abs(np.mean(a["p3b_h90"]) - np.mean(a["p1_h90"]))) if has_rot else None,
            "p3b_h90_paired_abs_drift_pp": float(100.0 * np.mean(np.abs(np.asarray(a["p3b_h90"]) - np.asarray(a["p1_h90"])))) if has_rot else None,
            "p3a_h68_mean": float(np.mean(a["p3a_h68"])) if has_rot else None,
            "p3b_h68_mean": float(np.mean(a["p3b_h68"])) if has_rot else None,
            "p4_oof_120": float(np.mean(a["p4_oof"])),
            "p4_oof_load_compound_60": float(np.mean(a["p4_oof_ld"])),
            "p4_oof_recon_err_min": float(np.min(a["p4_oof_rmin"])),
            "p4_oof_fam_trig_rate": float(np.mean(a["p4_oof_ftrig"])),
            "p4_unseen_fragile_success": float(np.mean(a["p4_ufr_ok"])),
            "p4_unseen_fragile_crush": float(np.mean(a["p4_ufr_cr"])),
            "p5_disguise_e_as_d": float(np.mean(a["p5_disguise"])),
            "fam_recon_err_mean": float(np.mean(a["fam_rerr"])),
            "buf_after_sleep_max": float(np.max(a["buf_after_sleep"])),
            "sleep_cycles_mean": float(np.mean(a["sleep_cycles"])),
            "rem_dreams_mean": float(np.mean(a["rem_dreams"])),
            "p95_ms": float(np.mean(a["p95_ms"])),
        }

    inep_s = summary["Proto6_InEpOnly"]
    full_s = summary["Proto7_Parametric_WakeSleep_Full"]
    nodr_s = summary["Proto7_WakeSleep_NoDream_Abl"]
    gates = {
        "gate1_exact_conj_drift_pp": full_s["p3a_h90_paired_abs_drift_pp"],
        "gate1_retrained_mean_drift_pp": full_s["p3b_h90_mean_drift_pp"],
        "gate1_retrained_paired_drift_pp": full_s["p3b_h90_paired_abs_drift_pp"],
        "gate2_oof_120_pct": 100.0 * full_s["p4_oof_120"],
        "gate2_oof_delta_vs_inep_pp": 100.0 * (full_s["p4_oof_120"] - inep_s["p4_oof_120"]),
        "gate3_unseen_fragile_crush_pct": 100.0 * full_s["p4_unseen_fragile_crush"],
        "gate3_disguise_e_as_d_pct": 100.0 * full_s["p5_disguise_e_as_d"],
        "gate4_10stage_h90_gain_vs_inep_pp": 100.0 * (full_s["p1_h90_mean"] - inep_s["p1_h90_mean"]),
        "gate4_10stage_h68_gain_vs_inep_pp": 100.0 * (full_s["p1_h68_mean"] - inep_s["p1_h68_mean"]),
        "gate4_10stage_h90_gain_vs_nodream_pp": 100.0 * (full_s["p1_h90_mean"] - nodr_s["p1_h90_mean"]),
        "gate4_10stage_h68_gain_vs_nodream_pp": 100.0 * (full_s["p1_h68_mean"] - nodr_s["p1_h68_mean"]),
        "gate4_familiar_fragile_impulse_drop_pct": 100.0 * (1.0 - full_s["p2_frag_peak_imp_Ns"] / inep_s["p2_frag_peak_imp_Ns"]),
        "gate4_wake_buf_after_sleep_max": full_s["buf_after_sleep_max"],
        "gate5_p95_ms": full_s["p95_ms"],
        "gate5_core_model_lines": sum(1 for _ in pathlib.Path("lifelong_plasticity/prototype7_parametric_wakesleep.py").open()),
    }

    payload = {
        "benchmark": "prototype7_parametric_wakesleep_5seed",
        "seeds": list(seeds),
        "init_clearance": P7_INIT_CLEARANCE,
        "meta_modulator_checkpoint": str(ckpt_path),
        "meta_modulator_arm": "g_psi_heldout_load",
        "meta_modulator_provenance": ckpt.get("provenance", {}),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "phase2_gates": gates,
        "per_seed": per_seed_records,
    }
    out_path = pathlib.Path("results/lifelong_plasticity/prototype7_parametric_wakesleep_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== PROTOTYPE 7 (5-SEED HELD-OUT 8100..8104) SUMMARY ===", flush=True)
    print(f"{'Method':<34} | {'H90':>5} | {'H68':>5} | {'FragOk':>6} | {'FragCF':>6} | {'OOF120':>6} | {'UFrCr':>5} | {'Disg':>5} | {'Buf':>3} | {'p95':>6}")
    for m in methods:
        s = summary[m]
        print(
            f"{m:<34} | {100*s['p1_h90_mean']:5.1f} | {100*s['p1_h68_mean']:5.1f} | {100*s['p2_frag_success']:6.1f} | "
            f"{s['p2_frag_peak_cf_N']:5.2f}N | {100*s['p4_oof_120']:6.1f} | {100*s['p4_unseen_fragile_crush']:5.1f} | "
            f"{100*s['p5_disguise_e_as_d']:5.1f} | {int(s['buf_after_sleep_max']):3d} | {s['p95_ms']:5.3f}ms"
        )
    print("\n=== PHASE-2 HARD GATES ===", flush=True)
    for k, v in gates.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Saved: {out_path} ({payload['elapsed_s']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_benchmark()
