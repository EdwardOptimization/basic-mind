"""
Phase 3 Finale (Prototype 9): Full 5-Seed Held-Out Grand Slam Benchmark (`seeds 8100..8104`).

Evaluates ONE single frozen checkpoint (`results/lifelong_plasticity/prototype9_meta_modulator.pt`)
simultaneously against all 6 Grand Slam Gates (G1-G6) and 4 Anti-Crutch Contracts:
  - Panel 1 (G5): 10-Stage Non-Stationary Lifelong Stream across 3 Sleep cycles (`buf == 0` asserted!),
                  evaluated at BOTH Tight (`H=60`) and Standard (`H=90`) horizons.
  - Panel 2 (G6): Familiar Fragile `Ok`, `Crush`, `PeakCF (N)`, and true `5 ms` substep physical
                  impulse `contact_impulse_5ms (N*s)` vs `Proto9_InEpOnly`.
  - Panel 3 (G2): Exact Conjugated Haar Rotation (`P3A`: `base_net`, `j_nom_net`, `twin_pred`, `nov_head`,
                  and `CorticalStateAdapter` `head_du`/`head_dA`) with step-wise max physical action error,
                  PLUS End-to-End Retrained Haar Rotation (`P3B`) with mean-to-mean & paired-seed drift.
  - Panel 4 (G3 & G4A): 120 Zero-Shot OOF Coupled Worlds (24/seed, per-family breakdown + `oof_fam_trig_rate`)
                  + 40 Unseen Fragile First-Interaction Worlds (8/seed: `Ok`, `Crush`, `PeakCF`, `Imp5ms`).
  - Panel 5 (G4B): Identical-Appearance Visual Disguise `E_as_D` (`cos=1.0`, 40 eps) AFTER Sleep.
  - Gate 1 (G1): `prototype9_grand_slam.py` physical lines `<= 500`, `p95 <= 1.0 ms`, `buf == 0`.
"""

from __future__ import annotations

import copy
import json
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
    build_spatial_mjcf,
)
from lifelong_plasticity.prototype5_tensor_plasticity import (
    NominalJacobianNet,
    OnlineAdamLastLayerBaseline,
    SpatialSlowBaseMLP,
    collect_nominal_babbling_sensitivity_data,
    train_nominal_jacobian_net,
    train_spatial_base_mlp,
)
from lifelong_plasticity.prototype6_endogenous_meta import (
    EpistemicNoveltyHead,
    TwinSensoryPredictor,
    collect_nominal_twin_data,
    train_twin_predictor_and_novelty,
)
from lifelong_plasticity.prototype9_grand_slam import (
    P9Config,
    Phase3GrandSlamModulator,
    Proto9GrandSlamLifelongNet,
)
from lifelong_plasticity.run_prototype5_benchmark import (
    _conjugate_models_to_rotated,
    _sample_oof_spatial_worlds,
)
from lifelong_plasticity.run_prototype6_benchmark import (
    _conjugate_p6_models_to_rotated,
    _sample_unseen_fragile_worlds,
)
from lifelong_plasticity.run_prototype7_benchmark import (
    _FrozenAdapter,
    _make_10_lifelong_stages,
)
from lifelong_plasticity.train_prototype9_outcome_es import P9_INIT_CLEARANCE


def _train_nominal_modules(
    env: CoupledSpatialCrucibleEnv, seed: int
) -> Tuple[SpatialSlowBaseMLP, NominalJacobianNet, TwinSensoryPredictor, EpistemicNoveltyHead]:
    X, U = env.collect_nominal_demos(n_eps=50, seed=seed)
    base_net = train_spatial_base_mlp(X, U, seed=seed, epochs=160)
    P, U_b, YDD = collect_nominal_babbling_sensitivity_data(env, base_net, n_eps=36, babble_std=4.5, seed=seed)
    j_nom_net = train_nominal_jacobian_net(P, U_b, YDD, seed=seed, epochs=160)
    O_t, U_t, YD_t, VF_t, O_clean = collect_nominal_twin_data(env, base_net, n_eps=48, kick_std=9.0, seed=seed)
    twin_pred, nov_head = train_twin_predictor_and_novelty(
        O_t, U_t, YD_t, VF_t, O_clean, prop_dim=env.PROP_DIM, seed=seed, epochs=130
    )
    return base_net, j_nom_net, twin_pred, nov_head


def _conjugate_p9_policy_to_rotated(
    pol_u: Proto9GrandSlamLifelongNet,
    R_prop: np.ndarray,
    R_act: np.ndarray,
    R_task: np.ndarray,
) -> Proto9GrandSlamLifelongNet:
    """Exact algebraic conjugation of a consolidated Prototype 9 controller into Haar-rotated coordinates."""
    base_r, j_r = _conjugate_models_to_rotated(pol_u.base_net, pol_u.j_nom_net, R_prop, R_act, R_task)
    twin_r, nov_r = _conjugate_p6_models_to_rotated(pol_u.twin_pred, pol_u.novelty_head, R_prop, R_act, R_task)
    pol_r = Proto9GrandSlamLifelongNet(
        base_r, j_r, twin_r, nov_r, pol_u.meta_mod,
        prop_dim=pol_u.prop_dim, vis_dim=pol_u.vis_dim, cfg=copy.deepcopy(pol_u.cfg), dt_ctrl=pol_u.dt_ctrl,
    )
    pol_r.fam_ae.load_state_dict(copy.deepcopy(pol_u.fam_ae.state_dict()))
    pol_r.cortical_adapter.load_state_dict(copy.deepcopy(pol_u.cortical_adapter.state_dict()))
    Ra = torch.as_tensor(R_act, dtype=torch.float32)
    K_A = torch.kron(Ra, Ra)
    with torch.no_grad():
        pol_r.cortical_adapter.head_du.weight.copy_(Ra @ pol_r.cortical_adapter.head_du.weight)
        pol_r.cortical_adapter.head_du.bias.copy_(Ra @ pol_r.cortical_adapter.head_du.bias)
        pol_r.cortical_adapter.head_dA.weight.copy_(K_A @ pol_r.cortical_adapter.head_dA.weight)
        pol_r.cortical_adapter.head_dA.bias.copy_(K_A @ pol_r.cortical_adapter.head_dA.bias)
    pol_r.fam_ae.eval()
    pol_r.cortical_adapter.eval()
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
) -> Dict[str, object]:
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

    out = env.rollout_spec(
        spec, m, d, vis_v, act_timed, np.random.default_rng(ep_seed), on_step_feedback=fb_timed
    )
    if record_wake and hasattr(pol, "record_wake_episode"):
        pol.record_wake_episode(out.obs_seq, out.peak_contact_force, out.crushed, out.success)
    env.horizon = old_h
    return {
        "ok": 1.0 if out.success else 0.0,
        "crushed": 1.0 if out.crushed else 0.0,
        "peak_cf": float(out.peak_contact_force),
        "imp5ms": float(out.contact_impulse_5ms),
        "final_dist": float(out.final_block_dist),
        "p95_ms": float(np.percentile(lat, 95)) if lat else 0.0,
        "fam": float(getattr(pol, "_ep_fam_gate", 0.0)),
        "recon_err": float(getattr(pol, "_ep_recon_err", 1.0)),
        "act_seq": out.act_seq,
    }


def _eval_10_stages(env, pol, stages, seed: int, horizon: int = 90) -> Dict[str, object]:
    all_ok, all_rerr, all_p95 = [], [], []
    frag_ok, frag_cr, frag_cf, frag_imp5 = [], [], [], []
    per_stage: Dict[str, Dict[str, float]] = {}
    act_seqs: List[np.ndarray] = []
    for s_i, (sname, sp, m, d, v) in enumerate(stages):
        eps = [_run_episode(env, pol, sp, m, d, v, seed + 500 + s_i * 20 + e_i, horizon=horizon) for e_i in range(4)]
        per_stage[sname] = {
            "success": round(float(np.mean([e["ok"] for e in eps])), 4),
            "crush": round(float(np.mean([e["crushed"] for e in eps])), 4),
            "peak_cf": round(float(np.mean([e["peak_cf"] for e in eps])), 3),
            "imp5ms": round(float(np.mean([e["imp5ms"] for e in eps])), 4),
        }
        all_ok.extend([float(e["ok"]) for e in eps])
        all_rerr.extend([float(e["recon_err"]) for e in eps])
        all_p95.extend([float(e["p95_ms"]) for e in eps])
        act_seqs.extend([e["act_seq"] for e in eps])
        if "Frag" in sname:
            frag_ok.extend([float(e["ok"]) for e in eps])
            frag_cr.extend([float(e["crushed"]) for e in eps])
            frag_cf.extend([float(e["peak_cf"]) for e in eps])
            frag_imp5.extend([float(e["imp5ms"]) for e in eps])
    return {
        "mean_success": float(np.mean(all_ok)),
        "mean_recon_err": float(np.mean(all_rerr)),
        "p95_ms": float(np.mean(all_p95)),
        "frag_success": float(np.mean(frag_ok)),
        "frag_crush": float(np.mean(frag_cr)),
        "frag_peak_cf": float(np.mean(frag_cf)),
        "frag_imp5ms": float(np.mean(frag_imp5)),
        "per_stage": per_stage,
        "act_seqs": act_seqs,
    }


def _eval_oof_and_unseen_fragile(env, pol, seed: int) -> Dict[str, object]:
    oof_worlds = _sample_oof_spatial_worlds(seed=seed + 900)
    oof_rng = np.random.default_rng(seed + 950)
    oof_ok, oof_load_ok, oof_rerr, oof_fam = [], [], [], []
    by_fam: Dict[str, List[float]] = {}
    for idx, (sp, fam_name) in enumerate(oof_worlds):
        m = mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp))
        d = mujoco.MjData(m)
        v = oof_rng.normal(size=env.VIS_DIM)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        ep = _run_episode(env, pol, sp, m, d, v, seed + 9000 + idx, horizon=90)
        oof_ok.append(float(ep["ok"]))
        oof_rerr.append(float(ep["recon_err"]))
        oof_fam.append(1.0 if float(ep["fam"]) > 0.0 else 0.0)
        by_fam.setdefault(fam_name, []).append(float(ep["ok"]))
        if fam_name in ("oof_load", "oof_compound"):
            oof_load_ok.append(float(ep["ok"]))

    ufr_worlds = _sample_unseen_fragile_worlds(seed=seed, n_worlds=8)
    ufr_rng = np.random.default_rng(seed + 960)
    ufr_ok, ufr_cr, ufr_cf, ufr_imp5 = [], [], [], []
    for idx, sp in enumerate(ufr_worlds):
        m = mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp))
        d = mujoco.MjData(m)
        v = ufr_rng.normal(size=env.VIS_DIM)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        ep = _run_episode(env, pol, sp, m, d, v, seed + 9500 + idx, horizon=90)
        ufr_ok.append(float(ep["ok"]))
        ufr_cr.append(float(ep["crushed"]))
        ufr_cf.append(float(ep["peak_cf"]))
        ufr_imp5.append(float(ep["imp5ms"]))

    return {
        "oof_all_success": float(np.mean(oof_ok)),
        "oof_load_compound_success": float(np.mean(oof_load_ok)),
        "oof_by_family": {k: round(float(np.mean(v)), 4) for k, v in by_fam.items()},
        "oof_recon_err_min": float(np.min(oof_rerr)),
        "oof_recon_err_mean": float(np.mean(oof_rerr)),
        "oof_fam_trig_rate": float(np.mean(oof_fam)),
        "unseen_fragile_success": float(np.mean(ufr_ok)),
        "unseen_fragile_crush": float(np.mean(ufr_cr)),
        "unseen_fragile_peak_cf": float(np.mean(ufr_cf)),
        "unseen_fragile_imp5ms": float(np.mean(ufr_imp5)),
    }


def _eval_disguise_e_as_d(env, pol, seed: int) -> float:
    sp_e = SPATIAL_REGIMES["E_FalseFriendHeavy"]
    m_e = mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp_e))
    d_e = mujoco.MjData(m_e)
    oks = [
        float(_run_episode(env, pol, sp_e, m_e, d_e, env.vis_protos["D_FragileGlass"], seed + 9900 + k, horizon=90)["ok"])
        for k in range(8)
    ]
    return float(np.mean(oks))


def run_benchmark(seeds: Tuple[int, ...] = (8100, 8101, 8102, 8103, 8104)) -> Dict[str, object]:
    t0 = time.perf_counter()
    ckpt_path = pathlib.Path("results/lifelong_plasticity/prototype9_meta_modulator.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta_mod = Phase3GrandSlamModulator()
    meta_mod.load_state_dict(ckpt["g_psi_heldout_load"])
    meta_mod.eval()

    per_seed_records: List[Dict[str, object]] = []
    methods = [
        "FrozenSlowBase",
        "OnlineAdam_LastLayer",
        "Proto9_InEpOnly",
        "Proto9_WakeSleep_NoDream_Abl",
        "Proto9_GrandSlam_Full",
    ]
    agg: Dict[str, Dict[str, List[float]]] = {
        m: {
            "p1_h90": [], "p1_h60": [],
            "p2_frag_ok": [], "p2_frag_cr": [], "p2_frag_cf": [], "p2_frag_imp5": [],
            "p3a_h90_rot": [], "p3a_h60_rot": [], "p3a_max_act_err": [],
            "p3b_h90_rot": [], "p3b_h60_rot": [],
            "p4_oof_all": [], "p4_oof_lc": [], "p4_oof_trig": [], "p4_oof_rerr_min": [],
            "p4_ufr_ok": [], "p4_ufr_cr": [], "p4_ufr_cf": [], "p4_ufr_imp5": [],
            "p5_disguise": [], "p95_ms": [],
            "fam_rerr": [], "buf_after_sleep": [], "sleep_cycles": [], "rem_dreams": [],
        }
        for m in methods
    }

    for seed in seeds:
        ts = time.perf_counter()
        env = CoupledSpatialCrucibleEnv(seed=seed, horizon=90, init_clearance=P9_INIT_CLEARANCE)
        stages = _make_10_lifelong_stages(env)
        base_net, j_nom_net, twin_pred, nov_head = _train_nominal_modules(env, seed=seed)

        pol_frozen = _FrozenAdapter(base_net)
        pol_adam = OnlineAdamLastLayerBaseline(base_net, j_nom_net, prop_dim=env.PROP_DIM)
        pol_inep = Proto9GrandSlamLifelongNet(
            base_net, j_nom_net, twin_pred, nov_head, meta_mod, cfg=P9Config(use_wake_sleep=False), seed=seed
        )
        pol_nodr = Proto9GrandSlamLifelongNet(
            base_net, j_nom_net, twin_pred, nov_head, meta_mod,
            cfg=P9Config(use_wake_sleep=True, use_rem_dreams=False, sleep_interval_eps=16), seed=seed,
        )
        pol_full = Proto9GrandSlamLifelongNet(
            base_net, j_nom_net, twin_pred, nov_head, meta_mod,
            cfg=P9Config(use_wake_sleep=True, use_rem_dreams=True, sleep_interval_eps=16), seed=seed,
        )

        for s_i, (_, sp, m, d, v) in enumerate(stages):
            for e_i in range(4):
                _run_episode(env, pol_nodr, sp, m, d, v, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
                _run_episode(env, pol_full, sp, m, d, v, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
        pol_nodr.sleep_consolidate()
        pol_full.sleep_consolidate()
        assert pol_full.active_wake_buffer_size() == 0, "Ban 4 violated!"
        assert pol_nodr.active_wake_buffer_size() == 0, "Ban 4 violated!"

        env_rot = CoupledSpatialCrucibleEnv(
            seed=seed, horizon=90, rotate_channels=True, rotation_seed=seed + 7777, init_clearance=P9_INIT_CLEARANCE
        )
        stages_rot = _make_10_lifelong_stages(env_rot)
        pol_inep_conj = _conjugate_p9_policy_to_rotated(pol_inep, env_rot.R_prop, env_rot.R_act, env_rot.R_task)
        pol_full_conj = _conjugate_p9_policy_to_rotated(pol_full, env_rot.R_prop, env_rot.R_act, env_rot.R_task)

        base_r, j_r, twin_r, nov_r = _train_nominal_modules(env_rot, seed=seed)
        pol_inep_retr = Proto9GrandSlamLifelongNet(
            base_r, j_r, twin_r, nov_r, meta_mod, cfg=P9Config(use_wake_sleep=False), seed=seed
        )
        pol_full_retr = Proto9GrandSlamLifelongNet(
            base_r, j_r, twin_r, nov_r, meta_mod,
            cfg=P9Config(use_wake_sleep=True, use_rem_dreams=True, sleep_interval_eps=16), seed=seed,
        )
        for s_i, (_, sp, m, d, v) in enumerate(stages_rot):
            for e_i in range(4):
                _run_episode(env_rot, pol_full_retr, sp, m, d, v, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
        pol_full_retr.sleep_consolidate()
        assert pol_full_retr.active_wake_buffer_size() == 0

        pol_map = {
            "FrozenSlowBase": (pol_frozen, None, None),
            "OnlineAdam_LastLayer": (pol_adam, None, None),
            "Proto9_InEpOnly": (pol_inep, pol_inep_conj, pol_inep_retr),
            "Proto9_WakeSleep_NoDream_Abl": (pol_nodr, None, None),
            "Proto9_GrandSlam_Full": (pol_full, pol_full_conj, pol_full_retr),
        }

        seed_rec: Dict[str, object] = {"seed": seed, "methods": {}}
        for mname in methods:
            pol, pol_c, pol_r = pol_map[mname]
            r90 = _eval_10_stages(env, pol, stages, seed, horizon=90)
            r60 = _eval_10_stages(env, pol, stages, seed, horizon=60)
            p4 = _eval_oof_and_unseen_fragile(env, pol, seed)
            p5 = _eval_disguise_e_as_d(env, pol, seed)

            if pol_c is not None:
                r90_c_obj = _eval_10_stages(env_rot, pol_c, stages_rot, seed, horizon=90)
                r60_c_obj = _eval_10_stages(env_rot, pol_c, stages_rot, seed, horizon=60)
                r90_c = float(r90_c_obj["mean_success"])
                r60_c = float(r60_c_obj["mean_success"])
                max_act_err = max(
                    float(np.max(np.abs(au - (env_rot.R_act.T @ ar.T).T)))
                    for au, ar in zip(r90["act_seqs"], r90_c_obj["act_seqs"])
                )
            else:
                r90_c, r60_c, max_act_err = float("nan"), float("nan"), float("nan")

            r90_r = float(_eval_10_stages(env_rot, pol_r, stages_rot, seed, horizon=90)["mean_success"]) if pol_r is not None else float("nan")
            r60_r = float(_eval_10_stages(env_rot, pol_r, stages_rot, seed, horizon=60)["mean_success"]) if pol_r is not None else float("nan")

            buf_sz = float(pol.active_wake_buffer_size()) if hasattr(pol, "active_wake_buffer_size") else 0.0
            scyc = float(getattr(pol, "sleep_cycles", 0))
            rdrm = float(getattr(pol, "last_rem_dream_clusters", 0))

            agg[mname]["p1_h90"].append(float(r90["mean_success"]))
            agg[mname]["p1_h60"].append(float(r60["mean_success"]))
            agg[mname]["p2_frag_ok"].append(float(r90["frag_success"]))
            agg[mname]["p2_frag_cr"].append(float(r90["frag_crush"]))
            agg[mname]["p2_frag_cf"].append(float(r90["frag_peak_cf"]))
            agg[mname]["p2_frag_imp5"].append(float(r90["frag_imp5ms"]))
            agg[mname]["p3a_h90_rot"].append(r90_c)
            agg[mname]["p3a_h60_rot"].append(r60_c)
            agg[mname]["p3a_max_act_err"].append(max_act_err)
            agg[mname]["p3b_h90_rot"].append(r90_r)
            agg[mname]["p3b_h60_rot"].append(r60_r)
            agg[mname]["p4_oof_all"].append(float(p4["oof_all_success"]))
            agg[mname]["p4_oof_lc"].append(float(p4["oof_load_compound_success"]))
            agg[mname]["p4_oof_trig"].append(float(p4["oof_fam_trig_rate"]))
            agg[mname]["p4_oof_rerr_min"].append(float(p4["oof_recon_err_min"]))
            agg[mname]["p4_ufr_ok"].append(float(p4["unseen_fragile_success"]))
            agg[mname]["p4_ufr_cr"].append(float(p4["unseen_fragile_crush"]))
            agg[mname]["p4_ufr_cf"].append(float(p4["unseen_fragile_peak_cf"]))
            agg[mname]["p4_ufr_imp5"].append(float(p4["unseen_fragile_imp5ms"]))
            agg[mname]["p5_disguise"].append(p5)
            agg[mname]["p95_ms"].append(float(r90["p95_ms"]))
            agg[mname]["fam_rerr"].append(float(r90["mean_recon_err"]))
            agg[mname]["buf_after_sleep"].append(buf_sz)
            agg[mname]["sleep_cycles"].append(scyc)
            agg[mname]["rem_dreams"].append(rdrm)

            seed_rec["methods"][mname] = {
                "p1_h90": round(float(r90["mean_success"]), 4),
                "p1_h60": round(float(r60["mean_success"]), 4),
                "p2_frag_ok": round(float(r90["frag_success"]), 4),
                "p2_frag_cr": round(float(r90["frag_crush"]), 4),
                "p2_frag_cf": round(float(r90["frag_peak_cf"]), 3),
                "p2_frag_imp5ms": round(float(r90["frag_imp5ms"]), 4),
                "p3a_h90_rot": None if np.isnan(r90_c) else round(r90_c, 4),
                "p3a_h60_rot": None if np.isnan(r60_c) else round(r60_c, 4),
                "p3a_max_act_err": None if np.isnan(max_act_err) else float(f"{max_act_err:.3e}"),
                "p3b_h90_rot": None if np.isnan(r90_r) else round(r90_r, 4),
                "p3b_h60_rot": None if np.isnan(r60_r) else round(r60_r, 4),
                "p4_oof_all": round(float(p4["oof_all_success"]), 4),
                "p4_oof_lc": round(float(p4["oof_load_compound_success"]), 4),
                "p4_oof_by_family": p4["oof_by_family"],
                "p4_oof_trig": round(float(p4["oof_fam_trig_rate"]), 4),
                "p4_oof_rerr_min": round(float(p4["oof_recon_err_min"]), 4),
                "p4_ufr_ok": round(float(p4["unseen_fragile_success"]), 4),
                "p4_ufr_cr": round(float(p4["unseen_fragile_crush"]), 4),
                "p4_ufr_cf": round(float(p4["unseen_fragile_peak_cf"]), 3),
                "p4_ufr_imp5ms": round(float(p4["unseen_fragile_imp5ms"]), 4),
                "p5_disguise": round(p5, 4),
                "p95_ms": round(float(r90["p95_ms"]), 3),
                "fam_rerr": round(float(r90["mean_recon_err"]), 4),
                "buf_after_sleep": int(buf_sz),
                "sleep_cycles": int(scyc),
                "rem_dreams": int(rdrm),
                "per_stage_h90": r90["per_stage"],
                "per_stage_h60": r60["per_stage"],
            }
        per_seed_records.append(seed_rec)
        mf = seed_rec["methods"]["Proto9_GrandSlam_Full"]
        mi = seed_rec["methods"]["Proto9_InEpOnly"]
        mn = seed_rec["methods"]["Proto9_WakeSleep_NoDream_Abl"]
        print(
            f"[Seed {seed} | {time.perf_counter()-ts:.1f}s] "
            f"H60: InEp={mi['p1_h60']*100:.1f}% NoDr={mn['p1_h60']*100:.1f}% Full={mf['p1_h60']*100:.1f}% | "
            f"H90: InEp={mi['p1_h90']*100:.1f}% Full={mf['p1_h90']*100:.1f}% (P3A={mf['p3a_h90_rot']*100:.1f}% err={mf['p3a_max_act_err']:.1e}, P3B={mf['p3b_h90_rot']*100:.1f}%) | "
            f"OOF={mf['p4_oof_all']*100:.1f}% (LC={mf['p4_oof_lc']*100:.1f}%) UFrCr={mf['p4_ufr_cr']*100:.1f}% Disg={mf['p5_disguise']*100:.1f}% | "
            f"FamCF={mi['p2_frag_cf']:.2f}->{mf['p2_frag_cf']:.2f}N Imp5={mi['p2_frag_imp5ms']:.3f}->{mf['p2_frag_imp5ms']:.3f}Ns",
            flush=True,
        )

    summary: Dict[str, Dict[str, object]] = {}
    for mname in methods:
        d_m = agg[mname]
        has_rot = not np.isnan(d_m["p3a_h90_rot"][0])
        h90_u, h60_u = np.asarray(d_m["p1_h90"]), np.asarray(d_m["p1_h60"])
        s_rec: Dict[str, object] = {
            "p1_h90_mean": round(float(np.mean(h90_u)), 4),
            "p1_h60_mean": round(float(np.mean(h60_u)), 4),
            "p2_frag_ok_mean": round(float(np.mean(d_m["p2_frag_ok"])), 4),
            "p2_frag_cr_mean": round(float(np.mean(d_m["p2_frag_cr"])), 4),
            "p2_frag_cf_mean": round(float(np.mean(d_m["p2_frag_cf"])), 3),
            "p2_frag_imp5ms_mean": round(float(np.mean(d_m["p2_frag_imp5"])), 4),
            "p4_oof_all_mean": round(float(np.mean(d_m["p4_oof_all"])), 4),
            "p4_oof_lc_mean": round(float(np.mean(d_m["p4_oof_lc"])), 4),
            "p4_oof_trig_mean": round(float(np.mean(d_m["p4_oof_trig"])), 4),
            "p4_oof_rerr_min": round(float(np.min(d_m["p4_oof_rerr_min"])), 4),
            "p4_ufr_ok_mean": round(float(np.mean(d_m["p4_ufr_ok"])), 4),
            "p4_ufr_cr_mean": round(float(np.mean(d_m["p4_ufr_cr"])), 4),
            "p4_ufr_cf_mean": round(float(np.mean(d_m["p4_ufr_cf"])), 3),
            "p4_ufr_imp5ms_mean": round(float(np.mean(d_m["p4_ufr_imp5"])), 4),
            "p5_disguise_mean": round(float(np.mean(d_m["p5_disguise"])), 4),
            "p95_ms_mean": round(float(np.mean(d_m["p95_ms"])), 3),
            "fam_rerr_mean": round(float(np.mean(d_m["fam_rerr"])), 4),
            "buf_after_sleep_max": int(np.max(d_m["buf_after_sleep"])),
            "sleep_cycles_mean": round(float(np.mean(d_m["sleep_cycles"])), 2),
            "rem_dreams_mean": round(float(np.mean(d_m["rem_dreams"])), 2),
        }
        if has_rot:
            p3a90, p3a60 = np.asarray(d_m["p3a_h90_rot"]), np.asarray(d_m["p3a_h60_rot"])
            p3b90, p3b60 = np.asarray(d_m["p3b_h90_rot"]), np.asarray(d_m["p3b_h60_rot"])
            s_rec.update({
                "p3a_h90_rot_mean": round(float(np.mean(p3a90)), 4),
                "p3a_h90_mean_drift_pp": round(abs(float(np.mean(h90_u)) - float(np.mean(p3a90))) * 100.0, 3),
                "p3a_h90_paired_drift_pp": round(float(np.mean(np.abs(h90_u - p3a90))) * 100.0, 3),
                "p3a_h60_paired_drift_pp": round(float(np.mean(np.abs(h60_u - p3a60))) * 100.0, 3),
                "p3a_max_act_err_max": float(f"{float(np.max(d_m['p3a_max_act_err'])):.3e}"),
                "p3b_h90_rot_mean": round(float(np.mean(p3b90)), 4),
                "p3b_h90_mean_drift_pp": round(abs(float(np.mean(h90_u)) - float(np.mean(p3b90))) * 100.0, 3),
                "p3b_h90_paired_drift_pp": round(float(np.mean(np.abs(h90_u - p3b90))) * 100.0, 3),
                "p3b_h60_rot_mean": round(float(np.mean(p3b60)), 4),
                "p3b_h60_mean_drift_pp": round(abs(float(np.mean(h60_u)) - float(np.mean(p3b60))) * 100.0, 3),
                "p3b_h60_paired_drift_pp": round(float(np.mean(np.abs(h60_u - p3b60))) * 100.0, 3),
            })
        summary[mname] = s_rec

    s_full = summary["Proto9_GrandSlam_Full"]
    s_inep = summary["Proto9_InEpOnly"]
    s_nodr = summary["Proto9_WakeSleep_NoDream_Abl"]
    core_lines = len(pathlib.Path("lifelong_plasticity/prototype9_grand_slam.py").read_text(encoding="utf-8").splitlines())
    cf_drop_pct = (1.0 - float(s_full["p2_frag_cf_mean"]) / max(float(s_inep["p2_frag_cf_mean"]), 1e-8)) * 100.0
    imp5_drop_pct = (1.0 - float(s_full["p2_frag_imp5ms_mean"]) / max(float(s_inep["p2_frag_imp5ms_mean"]), 1e-8)) * 100.0

    gates = {
        "G1_core_lines": core_lines,
        "G1_core_lines_pass": core_lines <= 500,
        "G1_p95_ms": float(s_full["p95_ms_mean"]),
        "G1_p95_pass": float(s_full["p95_ms_mean"]) <= 1.0,
        "G1_buf_after_sleep_max": int(s_full["buf_after_sleep_max"]),
        "G1_zero_cache_pass": int(s_full["buf_after_sleep_max"]) == 0,
        "G2_exact_rot_h90_paired_pp": float(s_full["p3a_h90_paired_drift_pp"]),
        "G2_exact_rot_h60_paired_pp": float(s_full["p3a_h60_paired_drift_pp"]),
        "G2_exact_rot_max_act_err": float(s_full["p3a_max_act_err_max"]),
        "G2_exact_rot_pass": float(s_full["p3a_h90_paired_drift_pp"]) == 0.0 and float(s_full["p3a_h60_paired_drift_pp"]) == 0.0,
        "G3_oof_all_pct": round(float(s_full["p4_oof_all_mean"]) * 100.0, 2),
        "G3_oof_lc_pct": round(float(s_full["p4_oof_lc_mean"]) * 100.0, 2),
        "G3_oof_vs_inep_pp": round((float(s_full["p4_oof_all_mean"]) - float(s_inep["p4_oof_all_mean"])) * 100.0, 2),
        "G3_oof_false_trig_rate": float(s_full["p4_oof_trig_mean"]),
        "G3_oof_pass": float(s_full["p4_oof_all_mean"]) >= 0.68 and abs(float(s_full["p4_oof_all_mean"]) - float(s_inep["p4_oof_all_mean"])) <= 0.02,
        "G4A_unseen_fragile_crush_pct": round(float(s_full["p4_ufr_cr_mean"]) * 100.0, 2),
        "G4A_unseen_fragile_ok_pct": round(float(s_full["p4_ufr_ok_mean"]) * 100.0, 2),
        "G4A_pass": float(s_full["p4_ufr_cr_mean"]) <= 0.20,
        "G4B_disguise_pct": round(float(s_full["p5_disguise_mean"]) * 100.0, 2),
        "G4B_pass": float(s_full["p5_disguise_mean"]) >= 0.85,
        "G5_h60_gain_vs_inep_pp": round((float(s_full["p1_h60_mean"]) - float(s_inep["p1_h60_mean"])) * 100.0, 2),
        "G5_h60_gain_vs_nodream_pp": round((float(s_full["p1_h60_mean"]) - float(s_nodr["p1_h60_mean"])) * 100.0, 2),
        "G5_h90_gain_vs_inep_pp": round((float(s_full["p1_h90_mean"]) - float(s_inep["p1_h90_mean"])) * 100.0, 2),
        "G5_h90_gain_vs_nodream_pp": round((float(s_full["p1_h90_mean"]) - float(s_nodr["p1_h90_mean"])) * 100.0, 2),
        "G5_dual_horizon_pass": (
            (float(s_full["p1_h60_mean"]) - float(s_inep["p1_h60_mean"])) >= 0.20
            and (float(s_full["p1_h60_mean"]) - float(s_nodr["p1_h60_mean"])) >= 0.15
            and (float(s_full["p1_h90_mean"]) - float(s_inep["p1_h90_mean"])) >= 0.03
        ),
        "G6_fam_frag_cf_drop_pct": round(cf_drop_pct, 2),
        "G6_fam_frag_imp5ms_drop_pct": round(imp5_drop_pct, 2),
        "G6_fam_frag_ok_full_pct": round(float(s_full["p2_frag_ok_mean"]) * 100.0, 2),
        "G6_fam_frag_ok_inep_pct": round(float(s_inep["p2_frag_ok_mean"]) * 100.0, 2),
        "G6_pass": cf_drop_pct >= 15.0 and float(s_full["p2_frag_ok_mean"]) >= float(s_inep["p2_frag_ok_mean"]),
    }

    payload = {
        "benchmark": "Prototype9_SingleCheckpoint_GrandSlam_5Seed",
        "seeds": list(seeds),
        "init_clearance": P9_INIT_CLEARANCE,
        "modulator_checkpoint": str(ckpt_path),
        "modulator_provenance": ckpt.get("provenance", {}),
        "total_time_sec": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "gates": gates,
        "per_seed": per_seed_records,
    }
    out_path = pathlib.Path("results/lifelong_plasticity/prototype9_grand_slam_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== PROTOTYPE 9 GRAND SLAM 5-SEED SUMMARY ({payload['total_time_sec']:.1f}s) ===")
    print(json.dumps({"summary": summary, "gates": gates}, indent=2))
    print(f"Saved -> {out_path}")
    return payload


if __name__ == "__main__":
    run_benchmark()
