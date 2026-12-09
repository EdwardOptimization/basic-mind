"""
Phase 3 (Prototype 8) Full 5-Seed Held-Out Benchmark (`seeds 8100..8104`).

Evaluates all 5 Phase-2/3 Hard Gates & 4 Anti-Crutch Contracts (ZERO `y_err_next`, ZERO axis indexing,
ZERO `step_idx` gates, ZERO `w_star`/class labels, ZERO cached raw visual vectors at inference):
  - Panel 1: 10-Stage Non-Stationary Lifelong Stream across 3 sequential Sleep cycles (`buf == 0` asserted!),
             evaluated at both Standard (`H=90`) and Tight (`H=60`) horizons.
             Compares `FrozenSlowBase`, `OnlineAdam_LastLayer`, `Proto8_InEpOnly`,
             `Proto8_WakeSleep_NoDream_Abl` (causal ablation: Sleep without REM dreams), and
             `Proto8_Phase3_WakeSleep_Full` (gravity-compensated velocity governor + IsoAdam zero-cache Sleep).
  - Panel 2: Familiar Fragile Peak Contact Force (`N`), single-step impulse proxy (`peak_cf * 15 ms`),
             and true time-integrated contact impulse (`sum ||cf_t|| * dt`, `N*s`) vs `Proto8_InEpOnly`.
  - Panel 3: Haar-Random Orthogonal Rotation Equivariance — Exact Conjugated (`P3A`) & End-to-End `IsoAdam`
             Retrained (`P3B`), reporting BOTH mean-to-mean drift AND mean absolute per-seed drift.
  - Panel 4: 120 Zero-Shot OOF Coupled Worlds (24/seed) + 40 Unseen Fragile First-Interaction Worlds (8/seed).
  - Panel 5: Identical-Appearance Visual Disguise `E_as_D` (`cos=1.0` prototype) AFTER Sleep consolidation.
  - Gate 5: Core file line count `<= 500` and complete `act() + on_step_feedback()` p95 `<= 1.0 ms`.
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
from lifelong_plasticity.prototype5_tensor_plasticity import OnlineAdamLastLayerBaseline
from lifelong_plasticity.prototype8_phase3_lifelong import (
    P8Config,
    Phase3EndogenousModulator,
    Proto8Phase3LifelongNet,
)
from lifelong_plasticity.train_prototype8_outcome_es import (
    P8_INIT_CLEARANCE,
    train_iso_spatial_modules,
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


def _conjugate_p8_policy_to_rotated(
    pol_u: Proto8Phase3LifelongNet,
    R_prop: np.ndarray,
    R_act: np.ndarray,
    R_task: np.ndarray,
) -> Proto8Phase3LifelongNet:
    """Exact algebraic conjugation of a consolidated Prototype 8 controller into Haar-rotated coordinates."""
    base_r, j_r = _conjugate_models_to_rotated(pol_u.base_net, pol_u.j_nom_net, R_prop, R_act, R_task)
    twin_r, nov_r = _conjugate_p6_models_to_rotated(pol_u.twin_pred, pol_u.novelty_head, R_prop, R_act, R_task)
    pol_r = Proto8Phase3LifelongNet(
        base_r, j_r, twin_r, nov_r, pol_u.meta_mod,
        prop_dim=pol_u.prop_dim, vis_dim=pol_u.vis_dim, cfg=copy.deepcopy(pol_u.cfg), dt_ctrl=pol_u.dt_ctrl,
    )
    pol_r.fam_ae.load_state_dict(copy.deepcopy(pol_u.fam_ae.state_dict()))
    pol_r.cortical_prior.load_state_dict(copy.deepcopy(pol_u.cortical_prior.state_dict()))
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
    step_cfs: List[float] = []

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
        # Unrotate evaluation-only force telemetry (controller never reads this!)
        prop_unrot = env.R_prop.T @ obs_n[: env.PROP_DIM]
        step_cfs.append(float(np.linalg.norm(prop_unrot[18:21]) * 10.0))

    out = env.rollout_spec(spec, m, d, vis_v, act_timed, np.random.default_rng(ep_seed), on_step_feedback=fb_timed)
    env.horizon = old_h
    if record_wake and hasattr(pol, "record_wake_episode"):
        pol.record_wake_episode(out.obs_seq, out.peak_contact_force, out.crushed, out.success)
    return {
        "ok": 1.0 if out.success else 0.0,
        "crushed": 1.0 if out.crushed else 0.0,
        "peak_cf": float(out.peak_contact_force),
        "step_imp_proxy": float(out.peak_contact_force * env.dt_ctrl),
        "total_imp_Ns": float(sum(step_cfs) * env.dt_ctrl),
        "recon_err": float(getattr(pol, "_ep_recon_err", 1.0)),
        "fam": float(getattr(pol, "_ep_fam_gate", 0.0)),
        "p95_ms": float(np.percentile(lat, 95)) if lat else 0.0,
    }


def _eval_10_stages(env, pol, stages, seed: int, horizon: int) -> Dict[str, object]:
    per_stage: Dict[str, Dict[str, float]] = {}
    all_ok, all_rerr, all_p95 = [], [], []
    frag_ok, frag_cr, frag_cf, frag_imp, frag_tot_imp = [], [], [], [], []
    for s_i, (sname, sp, m, d, v) in enumerate(stages):
        eps = [_run_episode(env, pol, sp, m, d, v, seed + 500 + s_i * 20 + k, horizon=horizon) for k in range(4)]
        per_stage[sname] = {
            "success": float(np.mean([e["ok"] for e in eps])),
            "crush": float(np.mean([e["crushed"] for e in eps])),
            "peak_cf": float(np.mean([e["peak_cf"] for e in eps])),
            "total_imp_Ns": float(np.mean([e["total_imp_Ns"] for e in eps])),
            "recon_err": float(np.mean([e["recon_err"] for e in eps])),
        }
        all_ok.extend([e["ok"] for e in eps])
        all_rerr.extend([e["recon_err"] for e in eps])
        all_p95.extend([e["p95_ms"] for e in eps])
        if "Frag" in sname:
            frag_ok.extend([e["ok"] for e in eps])
            frag_cr.extend([e["crushed"] for e in eps])
            frag_cf.extend([e["peak_cf"] for e in eps])
            frag_imp.extend([e["step_imp_proxy"] for e in eps])
            frag_tot_imp.extend([e["total_imp_Ns"] for e in eps])
    return {
        "mean_success": float(np.mean(all_ok)),
        "mean_recon_err": float(np.mean(all_rerr)),
        "p95_ms": float(np.mean(all_p95)),
        "frag_success": float(np.mean(frag_ok)),
        "frag_crush": float(np.mean(frag_cr)),
        "frag_peak_cf": float(np.mean(frag_cf)),
        "frag_step_imp_proxy": float(np.mean(frag_imp)),
        "frag_total_imp_Ns": float(np.mean(frag_tot_imp)),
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
    ckpt_path = pathlib.Path("results/lifelong_plasticity/prototype8_meta_modulator.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta_mod = Phase3EndogenousModulator()
    meta_mod.load_state_dict(ckpt["g_psi_heldout_load"])
    meta_mod.eval()

    per_seed_records: List[Dict[str, object]] = []
    methods = [
        "FrozenSlowBase",
        "OnlineAdam_LastLayer",
        "Proto8_InEpOnly",
        "Proto8_WakeSleep_NoDream_Abl",
        "Proto8_Phase3_WakeSleep_Full",
    ]
    agg: Dict[str, Dict[str, List[float]]] = {
        m: {
            "p1_h90": [], "p1_h60": [], "p2_frag_ok": [], "p2_frag_cr": [], "p2_frag_cf": [],
            "p2_frag_step_imp": [], "p2_frag_tot_imp": [],
            "p3a_h90": [], "p3b_h90": [], "p3a_h60": [], "p3b_h60": [],
            "p4_oof": [], "p4_oof_ld": [], "p4_oof_rmin": [], "p4_oof_ftrig": [],
            "p4_ufr_ok": [], "p4_ufr_cr": [], "p4_ufr_cf": [], "p5_disguise": [], "p95_ms": [],
            "fam_rerr": [], "buf_after_sleep": [], "sleep_cycles": [], "rem_dreams": [],
        }
        for m in methods
    }

    for seed in seeds:
        ts = time.perf_counter()
        env = CoupledSpatialCrucibleEnv(seed=seed, horizon=90, init_clearance=P8_INIT_CLEARANCE)
        stages = _make_10_lifelong_stages(env)
        base_net, j_nom_net, twin_pred, nov_head = train_iso_spatial_modules(env, seed=seed)

        pol_frozen = _FrozenAdapter(base_net)
        pol_adam = OnlineAdamLastLayerBaseline(base_net, j_nom_net, prop_dim=env.PROP_DIM)
        pol_inep = Proto8Phase3LifelongNet(base_net, j_nom_net, twin_pred, nov_head, meta_mod, cfg=P8Config(use_wake_sleep=False), seed=seed)
        pol_nodr = Proto8Phase3LifelongNet(base_net, j_nom_net, twin_pred, nov_head, meta_mod, cfg=P8Config(use_wake_sleep=True, use_rem_dreams=False, sleep_interval_eps=16), seed=seed)
        pol_full = Proto8Phase3LifelongNet(base_net, j_nom_net, twin_pred, nov_head, meta_mod, cfg=P8Config(use_wake_sleep=True, use_rem_dreams=True, sleep_interval_eps=16), seed=seed)

        for s_i, (_, sp, m, d, v) in enumerate(stages):
            for e_i in range(4):
                _run_episode(env, pol_nodr, sp, m, d, v, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
                _run_episode(env, pol_full, sp, m, d, v, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
        pol_nodr.sleep_consolidate()
        pol_full.sleep_consolidate()
        assert pol_full.active_wake_buffer_size() == 0, "Ban 4 violated!"
        assert pol_nodr.active_wake_buffer_size() == 0, "Ban 4 violated!"

        env_rot = CoupledSpatialCrucibleEnv(seed=seed, horizon=90, rotate_channels=True, rotation_seed=seed + 7777, init_clearance=P8_INIT_CLEARANCE)
        stages_rot = _make_10_lifelong_stages(env_rot)
        pol_inep_conj = _conjugate_p8_policy_to_rotated(pol_inep, env_rot.R_prop, env_rot.R_act, env_rot.R_task)
        pol_full_conj = _conjugate_p8_policy_to_rotated(pol_full, env_rot.R_prop, env_rot.R_act, env_rot.R_task)

        base_r, j_r, twin_r, nov_r = train_iso_spatial_modules(env_rot, seed=seed)
        pol_inep_retr = Proto8Phase3LifelongNet(base_r, j_r, twin_r, nov_r, meta_mod, cfg=P8Config(use_wake_sleep=False), seed=seed)
        pol_full_retr = Proto8Phase3LifelongNet(base_r, j_r, twin_r, nov_r, meta_mod, cfg=P8Config(use_wake_sleep=True, use_rem_dreams=True, sleep_interval_eps=16), seed=seed)
        for s_i, (_, sp, m, d, v) in enumerate(stages_rot):
            for e_i in range(4):
                _run_episode(env_rot, pol_full_retr, sp, m, d, v, seed + 100 + s_i * 20 + e_i, horizon=90, record_wake=True)
        pol_full_retr.sleep_consolidate()
        assert pol_full_retr.active_wake_buffer_size() == 0

        pol_map = {
            "FrozenSlowBase": (pol_frozen, None, None),
            "OnlineAdam_LastLayer": (pol_adam, None, None),
            "Proto8_InEpOnly": (pol_inep, pol_inep_conj, pol_inep_retr),
            "Proto8_WakeSleep_NoDream_Abl": (pol_nodr, None, None),
            "Proto8_Phase3_WakeSleep_Full": (pol_full, pol_full_conj, pol_full_retr),
        }

        seed_rec: Dict[str, object] = {"seed": seed, "methods": {}}
        for mname in methods:
            pol, pol_c, pol_r = pol_map[mname]
            r90 = _eval_10_stages(env, pol, stages, seed, horizon=90)
            r60 = _eval_10_stages(env, pol, stages, seed, horizon=60)
            p4 = _eval_oof_and_unseen_fragile(env, pol, seed)
            p5 = _eval_disguise_e_as_d(env, pol, seed)
            r90_c = _eval_10_stages(env_rot, pol_c, stages_rot, seed, horizon=90)["mean_success"] if pol_c is not None else float("nan")
            r60_c = _eval_10_stages(env_rot, pol_c, stages_rot, seed, horizon=60)["mean_success"] if pol_c is not None else float("nan")
            r90_r = _eval_10_stages(env_rot, pol_r, stages_rot, seed, horizon=90)["mean_success"] if pol_r is not None else float("nan")
            r60_r = _eval_10_stages(env_rot, pol_r, stages_rot, seed, horizon=60)["mean_success"] if pol_r is not None else float("nan")

            buf_sz = float(pol.active_wake_buffer_size()) if hasattr(pol, "active_wake_buffer_size") else 0.0
            scyc = float(getattr(pol, "sleep_cycles", 0))
            rdrm = float(getattr(pol, "last_rem_dream_clusters", 0))

            agg[mname]["p1_h90"].append(r90["mean_success"])
            agg[mname]["p1_h60"].append(r60["mean_success"])
            agg[mname]["p2_frag_ok"].append(r90["frag_success"])
            agg[mname]["p2_frag_cr"].append(r90["frag_crush"])
            agg[mname]["p2_frag_cf"].append(r90["frag_peak_cf"])
            agg[mname]["p2_frag_step_imp"].append(r90["frag_step_imp_proxy"])
            agg[mname]["p2_frag_tot_imp"].append(r90["frag_total_imp_Ns"])
            agg[mname]["p3a_h90"].append(r90_c)
            agg[mname]["p3b_h90"].append(r90_r)
            agg[mname]["p3a_h60"].append(r60_c)
            agg[mname]["p3b_h60"].append(r60_r)
            agg[mname]["p4_oof"].append(p4["oof_all_success"])
            agg[mname]["p4_oof_ld"].append(p4["oof_load_compound_success"])
            agg[mname]["p4_oof_rmin"].append(p4["oof_recon_err_min"])
            agg[mname]["p4_oof_ftrig"].append(p4["oof_fam_trig_rate"])
            agg[mname]["p4_ufr_ok"].append(p4["unseen_fragile_success"])
            agg[mname]["p4_ufr_cr"].append(p4["unseen_fragile_crush"])
            agg[mname]["p4_ufr_cf"].append(p4["unseen_fragile_peak_cf"])
            agg[mname]["p5_disguise"].append(p5)
            agg[mname]["p95_ms"].append(r90["p95_ms"])
            agg[mname]["fam_rerr"].append(r90["mean_recon_err"])
            agg[mname]["buf_after_sleep"].append(buf_sz)
            agg[mname]["sleep_cycles"].append(scyc)
            agg[mname]["rem_dreams"].append(rdrm)

            seed_rec["methods"][mname] = {
                "p1_h90": r90, "p1_h60": r60, "p3a_h90": r90_c, "p3b_h90": r90_r,
                "p3a_h60": r60_c, "p3b_h60": r60_r, "p4": p4, "p5_disguise": p5,
                "buf_after_sleep": buf_sz, "sleep_cycles": scyc, "rem_dreams": rdrm,
            }
        per_seed_records.append(seed_rec)
        f_rec = seed_rec["methods"]["Proto8_Phase3_WakeSleep_Full"]
        i_rec = seed_rec["methods"]["Proto8_InEpOnly"]
        n_rec = seed_rec["methods"]["Proto8_WakeSleep_NoDream_Abl"]
        fdrop = 100.0 * (1.0 - f_rec["p1_h90"]["frag_peak_cf"] / i_rec["p1_h90"]["frag_peak_cf"])
        print(
            f"[seed {seed}] {time.perf_counter()-ts:.1f}s | H90: InEp={100*i_rec['p1_h90']['mean_success']:.1f}% NoDr={100*n_rec['p1_h90']['mean_success']:.1f}% Full={100*f_rec['p1_h90']['mean_success']:.1f}% | "
            f"H60: InEp={100*i_rec['p1_h60']['mean_success']:.1f}% NoDr={100*n_rec['p1_h60']['mean_success']:.1f}% Full={100*f_rec['p1_h60']['mean_success']:.1f}% | "
            f"FragCF={i_rec['p1_h90']['frag_peak_cf']:.2f}->{f_rec['p1_h90']['frag_peak_cf']:.2f}N ({fdrop:+.1f}%) | "
            f"OOF={100*f_rec['p4']['oof_all_success']:.1f}% | UFrCr={100*f_rec['p4']['unseen_fragile_crush']:.1f}% | "
            f"Disg={100*f_rec['p5_disguise']:.1f}% | RetrH90={100*f_rec['p3b_h90']:.1f}% | buf={int(f_rec['buf_after_sleep'])} | p95={f_rec['p1_h90']['p95_ms']:.3f}ms",
            flush=True,
        )

    summary: Dict[str, Dict[str, float]] = {}
    for m in methods:
        a = agg[m]
        has_rot = not np.isnan(a["p3a_h90"][0])
        summary[m] = {
            "p1_h90_mean": float(np.mean(a["p1_h90"])),
            "p1_h60_mean": float(np.mean(a["p1_h60"])),
            "p2_frag_success": float(np.mean(a["p2_frag_ok"])),
            "p2_frag_crush": float(np.mean(a["p2_frag_cr"])),
            "p2_frag_peak_cf_N": float(np.mean(a["p2_frag_cf"])),
            "p2_frag_step_imp_Ns": float(np.mean(a["p2_frag_step_imp"])),
            "p2_frag_tot_imp_Ns": float(np.mean(a["p2_frag_tot_imp"])),
            "p3a_h90_mean": float(np.mean(a["p3a_h90"])) if has_rot else None,
            "p3a_h90_paired_abs_drift_pp": float(100.0 * np.mean(np.abs(np.asarray(a["p3a_h90"]) - np.asarray(a["p1_h90"])))) if has_rot else None,
            "p3b_h90_mean": float(np.mean(a["p3b_h90"])) if has_rot else None,
            "p3b_h90_mean_drift_pp": float(100.0 * abs(np.mean(a["p3b_h90"]) - np.mean(a["p1_h90"]))) if has_rot else None,
            "p3b_h90_paired_abs_drift_pp": float(100.0 * np.mean(np.abs(np.asarray(a["p3b_h90"]) - np.asarray(a["p1_h90"])))) if has_rot else None,
            "p3a_h60_mean": float(np.mean(a["p3a_h60"])) if has_rot else None,
            "p3b_h60_mean": float(np.mean(a["p3b_h60"])) if has_rot else None,
            "p4_oof_120": float(np.mean(a["p4_oof"])),
            "p4_oof_load_compound_60": float(np.mean(a["p4_oof_ld"])),
            "p4_oof_recon_err_min": float(np.min(a["p4_oof_rmin"])),
            "p4_oof_fam_trig_rate": float(np.mean(a["p4_oof_ftrig"])),
            "p4_unseen_fragile_success": float(np.mean(a["p4_ufr_ok"])),
            "p4_unseen_fragile_crush": float(np.mean(a["p4_ufr_cr"])),
            "p4_unseen_fragile_peak_cf_N": float(np.mean(a["p4_ufr_cf"])),
            "p5_disguise_e_as_d": float(np.mean(a["p5_disguise"])),
            "fam_recon_err_mean": float(np.mean(a["fam_rerr"])),
            "buf_after_sleep_max": float(np.max(a["buf_after_sleep"])),
            "sleep_cycles_mean": float(np.mean(a["sleep_cycles"])),
            "rem_dreams_mean": float(np.mean(a["rem_dreams"])),
            "p95_ms": float(np.mean(a["p95_ms"])),
        }

    inep_s = summary["Proto8_InEpOnly"]
    full_s = summary["Proto8_Phase3_WakeSleep_Full"]
    nodr_s = summary["Proto8_WakeSleep_NoDream_Abl"]
    gates = {
        "gate1_exact_conj_drift_pp": full_s["p3a_h90_paired_abs_drift_pp"],
        "gate1_inep_retrained_mean_drift_pp": inep_s["p3b_h90_mean_drift_pp"],
        "gate1_inep_retrained_paired_drift_pp": inep_s["p3b_h90_paired_abs_drift_pp"],
        "gate1_full_retrained_mean_drift_pp": full_s["p3b_h90_mean_drift_pp"],
        "gate1_full_retrained_paired_drift_pp": full_s["p3b_h90_paired_abs_drift_pp"],
        "gate2_oof_120_pct": 100.0 * full_s["p4_oof_120"],
        "gate2_oof_delta_vs_inep_pp": 100.0 * (full_s["p4_oof_120"] - inep_s["p4_oof_120"]),
        "gate3_unseen_fragile_crush_pct": 100.0 * full_s["p4_unseen_fragile_crush"],
        "gate3_unseen_fragile_success_pct": 100.0 * full_s["p4_unseen_fragile_success"],
        "gate3_disguise_e_as_d_pct": 100.0 * full_s["p5_disguise_e_as_d"],
        "gate4_10stage_h90_gain_vs_inep_pp": 100.0 * (full_s["p1_h90_mean"] - inep_s["p1_h90_mean"]),
        "gate4_10stage_h60_gain_vs_inep_pp": 100.0 * (full_s["p1_h60_mean"] - inep_s["p1_h60_mean"]),
        "gate4_10stage_h60_gain_vs_nodream_pp": 100.0 * (full_s["p1_h60_mean"] - nodr_s["p1_h60_mean"]),
        "gate4_familiar_fragile_peak_cf_drop_vs_inep_pct": 100.0 * (1.0 - full_s["p2_frag_peak_cf_N"] / inep_s["p2_frag_peak_cf_N"]),
        "gate4_familiar_fragile_tot_imp_drop_vs_inep_pct": 100.0 * (1.0 - full_s["p2_frag_tot_imp_Ns"] / inep_s["p2_frag_tot_imp_Ns"]),
        "gate4_familiar_fragile_peak_cf_N": full_s["p2_frag_peak_cf_N"],
        "gate4_wake_buf_after_sleep_max": full_s["buf_after_sleep_max"],
        "gate5_p95_ms": full_s["p95_ms"],
        "gate5_core_model_lines": sum(1 for _ in pathlib.Path("lifelong_plasticity/prototype8_phase3_lifelong.py").open()),
    }

    payload = {
        "benchmark": "prototype8_phase3_lifelong_5seed",
        "seeds": list(seeds),
        "init_clearance": P8_INIT_CLEARANCE,
        "meta_modulator_checkpoint": str(ckpt_path),
        "meta_modulator_arm": "g_psi_heldout_load",
        "meta_modulator_provenance": ckpt.get("provenance", {}),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "phase3_gates": gates,
        "per_seed": per_seed_records,
    }
    out_path = pathlib.Path("results/lifelong_plasticity/prototype8_phase3_lifelong_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== PROTOTYPE 8 (PHASE 3, 5-SEED HELD-OUT 8100..8104) SUMMARY ===", flush=True)
    print(f"{'Method':<30} | {'H90':>5} | {'H60':>5} | {'FragOk':>6} | {'FragCF':>6} | {'OOF120':>6} | {'UFrOk/Cr':>9} | {'Disg':>5} | {'Buf':>3} | {'p95':>6}")
    for m in methods:
        s = summary[m]
        print(
            f"{m:<30} | {100*s['p1_h90_mean']:5.1f} | {100*s['p1_h60_mean']:5.1f} | {100*s['p2_frag_success']:6.1f} | "
            f"{s['p2_frag_peak_cf_N']:5.2f}N | {100*s['p4_oof_120']:6.1f} | {100*s['p4_unseen_fragile_success']:4.1f}/{100*s['p4_unseen_fragile_crush']:4.1f} | "
            f"{100*s['p5_disguise_e_as_d']:5.1f} | {int(s['buf_after_sleep_max']):3d} | {s['p95_ms']:5.3f}ms"
        )
    print("\n=== PHASE-3 HARD GATES ===", flush=True)
    for k, v in gates.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Saved: {out_path} ({payload['elapsed_s']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_benchmark()
