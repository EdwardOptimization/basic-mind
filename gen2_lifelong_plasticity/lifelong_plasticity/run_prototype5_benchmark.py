"""
Phase 2 Milestone 1 (Prototype 5) Full 5-Seed Held-Out Benchmark (`seeds 8100..8104`).

Verifies Phase 2 Hard Gates 1, 2, and 5 (Anti-Crutch Contract Compliant):
  - Panel 1 (Unrotated 6-Regime 3-DoF Coupled Crucible): Nominal, MotorDecay, 75-deg ActuatorCrossMix,
    3D EccentricPayload, FragileGlass (strictly Boolean broken_t), Heavy FalseFriend.
  - Panel 2A (Exact Plasticity Equivariance): Identical underlying base & J_nom conjugated into
    Haar-random orthogonal coordinates `(R_prop, R_act, R_task)` -> tests exact 0 pp plasticity drift!
  - Panel 2B (End-to-End Retrained Orthogonal Rotation): Base MLP & NominalJacobianNet retrained
    100% from scratch inside randomly rotated `(R_prop, R_act, R_task)` -> tests `< 3.0 pp` drift!
  - Panel 3 (120 Zero-Shot OOF Coupled Worlds): 24 unseen worlds/seed spanning 3D eccentric payloads,
    coupled actuator rotations, compound motor+payload shifts, and heavy high-friction blocks!
  - Panel 4 (Visual Disguise `E_as_D`, cos=1.0 prototype): Heavy block wearing fragile glass appearance.
  - Complete per-step `act() + on_step_feedback()` p95 cycle timing (`<= 1.0 ms`).
"""

from __future__ import annotations

import copy
import json
import math
import pathlib
import time
from typing import Dict, List, Optional, Tuple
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
    NaiveAxisIndexedBaseline,
    NominalJacobianNet,
    OnlineAdamLastLayerBaseline,
    P5Config,
    Proto5TensorPlasticityNet,
    SpatialSlowBaseMLP,
    collect_nominal_babbling_sensitivity_data,
    train_nominal_jacobian_net,
    train_spatial_base_mlp,
)


def _conjugate_models_to_rotated(
    base_unrot: SpatialSlowBaseMLP,
    jnet_unrot: NominalJacobianNet,
    R_prop: np.ndarray,
    R_act: np.ndarray,
    R_task: np.ndarray,
) -> Tuple[SpatialSlowBaseMLP, NominalJacobianNet]:
    """
    Exact linear conjugation of pretrained `(base_net, j_nom_net)` into Haar-rotated coordinates
    `(R_prop, R_act, R_task)` so Panel 2A isolates plasticity-rule equivariance with zero SGD noise.
    """
    base_rot = copy.deepcopy(base_unrot).eval()
    jnet_rot = copy.deepcopy(jnet_unrot).eval()
    Rp = torch.as_tensor(R_prop, dtype=torch.float32)
    Ra = torch.as_tensor(R_act, dtype=torch.float32)
    Rt = torch.as_tensor(R_task, dtype=torch.float32)

    with torch.no_grad():
        # Input layer of base_net: obs_rot = [R_prop @ prop, vis] -> W1[:, :21] @ R_prop.T
        w1_b = base_rot.trunk[0].weight
        w1_b[:, :21].copy_(w1_b[:, :21] @ Rp.T)
        # Output motor head of base_net: u_rot = R_act @ u -> R_act @ W_slow, R_act @ b_slow
        base_rot.motor_head.weight.copy_(Ra @ base_rot.motor_head.weight)
        base_rot.motor_head.bias.copy_(Ra @ base_rot.motor_head.bias)

        # Input layer of j_nom_net: prop_rot = R_prop @ prop -> W1 @ R_prop.T
        jnet_rot.trunk[0].weight.copy_(jnet_rot.trunk[0].weight @ Rp.T)
        # Output J_nom: vec(R_task @ J @ R_act.T) = kron(R_task, R_act) @ vec(J)
        K_J = torch.kron(Rt, Ra)  # (9, 9)
        jnet_rot.head_J.weight.copy_(K_J @ jnet_rot.head_J.weight)
        jnet_rot.head_J.bias.copy_(K_J @ jnet_rot.head_J.bias)
        jnet_rot.head_b.weight.copy_(Rt @ jnet_rot.head_b.weight)
        jnet_rot.head_b.bias.copy_(Rt @ jnet_rot.head_b.bias)
    return base_rot, jnet_rot


def _sample_oof_spatial_worlds(seed: int, n_worlds: int = 24) -> List[Tuple[SpatialRegimeSpec, str]]:
    """
    Samples 24 fresh continuous Out-Of-Family coupled 3-DoF perturbation worlds per seed (120 across 5 seeds):
      0: 3D Eccentric Payload (random mass + random 3D offset)
      1: Coupled Actuator Rotation (random angle +/- 40..80 deg + random scale)
      2: Compound Simultaneous Shift (asymmetric 3-joint motor decay + 3D eccentric payload)
      3: Heavy High-Friction Block (random heavy mass + high friction)
    """
    rng = np.random.default_rng(seed + 5500)
    worlds: List[Tuple[SpatialRegimeSpec, str]] = []
    for i in range(n_worlds):
        fam = i % 4
        if fam == 0:
            pm = float(rng.uniform(0.65, 1.30))
            po = (float(rng.uniform(0.08, 0.16)), float(rng.uniform(-0.10, 0.10)), float(rng.uniform(-0.05, 0.05)))
            sp = SpatialRegimeSpec(f"oof_{i}_load", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), pm, po, float(rng.uniform(0.35, 0.60)), float(rng.uniform(0.32, 0.48)), 30.0)
            worlds.append((sp, "oof_load"))
        elif fam == 1:
            sign = 1.0 if rng.uniform() < 0.5 else -1.0
            deg = sign * float(rng.uniform(40.0, 80.0))
            sc = float(rng.uniform(0.68, 0.92))
            th = math.radians(deg)
            c, s = math.cos(th) * sc, math.sin(th) * sc
            # Randomly rotate either (j1,j2) or (j2,j3) pair!
            if (i // 4) % 2 == 0:
                mm = ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, sc))
            else:
                mm = ((sc, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))
            sp = SpatialRegimeSpec(f"oof_{i}_rot", mm, 0.02, (0.0, 0.0, 0.0), float(rng.uniform(0.38, 0.55)), float(rng.uniform(0.34, 0.46)), 30.0)
            worlds.append((sp, "oof_rot"))
        elif fam == 2:
            g1 = float(rng.uniform(0.50, 0.78))
            g2 = float(rng.uniform(0.50, 0.78))
            g3 = float(rng.uniform(0.50, 0.78))
            pm = float(rng.uniform(0.50, 1.00))
            po = (float(rng.uniform(0.07, 0.14)), float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.04, 0.04)))
            sp = SpatialRegimeSpec(f"oof_{i}_comp", ((g1, 0.0, 0.0), (0.0, g2, 0.0), (0.0, 0.0, g3)), pm, po, float(rng.uniform(0.40, 0.65)), float(rng.uniform(0.35, 0.50)), 30.0)
            worlds.append((sp, "oof_compound"))
        else:
            sp = SpatialRegimeSpec(f"oof_{i}_heavy", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), 0.02, (0.0, 0.0, 0.0), float(rng.uniform(1.35, 2.05)), float(rng.uniform(0.65, 0.82)), 48.0)
            worlds.append((sp, "oof_heavy"))
    return worlds


def _make_p5_method(name: str, base_net: SpatialSlowBaseMLP, j_nom_net: NominalJacobianNet):
    if name == "FrozenSlowBase":
        def afn(o, st=0):
            with torch.no_grad():
                return base_net(torch.as_tensor(o, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy().astype(np.float64)
        return afn, (lambda: None), None
    elif name == "NaiveAxisIndexed":
        p = NaiveAxisIndexedBaseline(base_net)
        return p.act, p.reset_episode, p.on_step_feedback
    elif name == "OnlineAdam_LastLayer":
        p = OnlineAdamLastLayerBaseline(base_net, j_nom_net)
        return p.act, p.reset_episode, p.on_step_feedback
    elif name == "Abl_Proto5_NoRLS_FixedJnom":
        p = Proto5TensorPlasticityNet(base_net, j_nom_net, cfg=P5Config(use_online_rls=False))
        return p.act, p.reset_episode, p.on_step_feedback
    elif name == "Proto5_TensorPlasticity_RLS":
        p = Proto5TensorPlasticityNet(base_net, j_nom_net, cfg=P5Config(use_online_rls=True))
        return p.act, p.reset_episode, p.on_step_feedback
    raise ValueError(name)


def _eval_6regimes(
    env: CoupledSpatialCrucibleEnv,
    act_fn,
    reset_fn,
    fb_fn,
    seed: int,
    n_eval: int = 8,
) -> Dict[str, float]:
    reg_scores: Dict[str, float] = {}
    cyc_ms: List[float] = []
    for idx, rname in enumerate(SPATIAL_REGIMES.keys()):
        rng = np.random.default_rng(seed * 100 + 900 + idx)
        ok = []
        for _ in range(n_eval):
            reset_fn()
            t_act = [0.0]

            def timed_act(o: np.ndarray, st: int) -> np.ndarray:
                t0 = time.perf_counter()
                u = act_fn(o, st)
                t_act[0] = (time.perf_counter() - t0) * 1000.0
                return u

            def timed_fb(o, u, no, yn, yen, brk, st) -> None:
                t0 = time.perf_counter()
                if fb_fn is not None:
                    fb_fn(o, u, no, yn, yen, brk, st)
                cyc_ms.append(t_act[0] + (time.perf_counter() - t0) * 1000.0)

            out = env.rollout(rname, timed_act, rng, noise_std=0.03, on_step_feedback=timed_fb)
            ok.append(1.0 if out.success else 0.0)
        reg_scores[rname] = float(np.mean(ok))
    reg_scores["mean_all6"] = float(np.mean([reg_scores[k] for k in SPATIAL_REGIMES.keys()]))
    reg_scores["cycle_p95_ms"] = float(np.percentile(cyc_ms, 95)) if cyc_ms else 0.0
    return reg_scores


def main() -> None:
    seeds = [8100, 8101, 8102, 8103, 8104]
    methods = [
        "FrozenSlowBase",
        "NaiveAxisIndexed",
        "OnlineAdam_LastLayer",
        "Abl_Proto5_NoRLS_FixedJnom",
        "Proto5_TensorPlasticity_RLS",
    ]
    per_seed: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}

    for s in seeds:
        env_unrot = CoupledSpatialCrucibleEnv(seed=s, horizon=90, rotate_channels=False)
        X_u, U_u = env_unrot.collect_nominal_demos(n_eps=40, seed=s)
        base_u = train_spatial_base_mlp(X_u, U_u, seed=s, epochs=140)
        P_u, Ub_u, YDD_u = collect_nominal_babbling_sensitivity_data(env_unrot, base_u, n_eps=36, babble_std=4.5, seed=s)
        jnet_u = train_nominal_jacobian_net(P_u, Ub_u, YDD_u, seed=s, epochs=140)

        # Panel 2A/2B rotated environment with Haar-random (R_prop, R_act, R_task)
        env_rot = CoupledSpatialCrucibleEnv(seed=s, horizon=90, rotate_channels=True, rotation_seed=s + 9999)
        base_conj, jnet_conj = _conjugate_models_to_rotated(base_u, jnet_u, env_rot.R_prop, env_rot.R_act, env_rot.R_task)

        # Panel 2B: End-to-end retrained 100% from scratch inside rotated coordinates!
        X_r, U_r = env_rot.collect_nominal_demos(n_eps=40, seed=s)
        base_r = train_spatial_base_mlp(X_r, U_r, seed=s, epochs=140)
        P_r, Ub_r, YDD_r = collect_nominal_babbling_sensitivity_data(env_rot, base_r, n_eps=36, babble_std=4.5, seed=s)
        jnet_r = train_nominal_jacobian_net(P_r, Ub_r, YDD_r, seed=s, epochs=140)

        # Panel 3: 24 OOF coupled worlds (120 total across 5 seeds)
        oof_worlds = _sample_oof_spatial_worlds(seed=s, n_worlds=24)
        oof_models = [mujoco.MjModel.from_xml_string(build_spatial_mjcf(sp)) for sp, _ in oof_worlds]
        oof_datas = [mujoco.MjData(m) for m in oof_models]
        vis_rng = np.random.default_rng(s + 6600)
        oof_vis = []
        for _ in oof_worlds:
            v = vis_rng.normal(size=env_unrot.VIS_DIM)
            oof_vis.append(v / max(float(np.linalg.norm(v)), 1e-12))

        for mname in methods:
            # Panel 1: Unrotated 6 regimes
            a1, r1, f1 = _make_p5_method(mname, base_u, jnet_u)
            p1 = _eval_6regimes(env_unrot, a1, r1, f1, seed=s, n_eval=8)

            # Panel 2A: Exact conjugated Haar-rotated 6 regimes
            a2a, r2a, f2a = _make_p5_method(mname, base_conj, jnet_conj)
            p2a = _eval_6regimes(env_rot, a2a, r2a, f2a, seed=s, n_eval=8)

            # Panel 2B: End-to-end retrained-from-scratch Haar-rotated 6 regimes
            a2b, r2b, f2b = _make_p5_method(mname, base_r, jnet_r)
            p2b = _eval_6regimes(env_rot, a2b, r2b, f2b, seed=s, n_eval=8)

            # Panel 3: 24 zero-shot OOF coupled worlds (fresh instance!)
            a3, r3, f3 = _make_p5_method(mname, base_u, jnet_u)
            rng_oof = np.random.default_rng(s + 5555)
            oof_all, oof_rot_list, oof_load_list = [], [], []
            for idx_w, (sp, fam) in enumerate(oof_worlds):
                r3()
                out_w = env_unrot.rollout_spec(sp, oof_models[idx_w], oof_datas[idx_w], oof_vis[idx_w], a3, rng_oof, on_step_feedback=f3)
                ok_v = 1.0 if out_w.success else 0.0
                oof_all.append(ok_v)
                if fam == "oof_rot":
                    oof_rot_list.append(ok_v)
                elif fam in ("oof_load", "oof_compound"):
                    oof_load_list.append(ok_v)

            # Panel 4: Identical-appearance visual disguise E_as_D (cos=1.0 prototype!)
            a4, r4, f4 = _make_p5_method(mname, base_u, jnet_u)
            rng_d = np.random.default_rng(s * 100 + 1301)
            disg_ok = []
            for _ in range(8):
                r4()
                out_d = env_unrot.rollout("E_FalseFriendHeavy", a4, rng_d, visual_key_override="D_FragileGlass", on_step_feedback=f4)
                disg_ok.append(1.0 if out_d.success else 0.0)

            per_seed[mname].append(
                {
                    "p1_all6": p1["mean_all6"],
                    "p1_nom": p1["Nominal"],
                    "p1_A_motor": p1["A_MotorDecay"],
                    "p1_B_xmix": p1["B_ActuatorCrossMix"],
                    "p1_C_load3d": p1["C_EccentricPayload3D"],
                    "p1_D_fragile": p1["D_FragileGlass"],
                    "p1_E_heavy": p1["E_FalseFriendHeavy"],
                    "p2a_conj_rot": p2a["mean_all6"],
                    "p2a_drift_pp": abs(p2a["mean_all6"] - p1["mean_all6"]) * 100.0,
                    "p2b_retrain_rot": p2b["mean_all6"],
                    "p2b_drift_pp": abs(p2b["mean_all6"] - p1["mean_all6"]) * 100.0,
                    "p3_oof_all24": float(np.mean(oof_all)),
                    "p3_oof_rot": float(np.mean(oof_rot_list)),
                    "p3_oof_load_comp": float(np.mean(oof_load_list)),
                    "p4_disguise_E_as_D": float(np.mean(disg_ok)),
                    "cycle_p95_ms": p1["cycle_p95_ms"],
                }
            )

    print("\n=== Phase 2 Milestone 1 (Prototype 5): 3-DoF Coupled Spatial + Haar Rotation + 120-World OOF (seeds 8100..8104) ===")
    hdr = (
        f"{'Method':28s} | {'P1_All6':>7s} | {'B_75Mix':>7s} | {'C_Ld3D':>6s} | {'E_Hvy':>5s} | "
        f"{'P2A_Rot':>7s} | {'d2A_pp':>6s} | {'P2B_Rot':>7s} | {'d2B_pp':>6s} | "
        f"{'P3_OOF':>6s} | {'OOF_Rt':>6s} | {'OOF_Ld':>6s} | {'P4_E>D':>6s} | {'CycMs':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))

    summary: Dict[str, Dict[str, float]] = {}
    for mname in methods:
        rows = per_seed[mname]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()}
        # Also record signed mean-to-mean drift across 5 seeds
        agg["p2a_mean_drift_pp"] = abs(agg["p2a_conj_rot"] - agg["p1_all6"]) * 100.0
        agg["p2b_mean_drift_pp"] = abs(agg["p2b_retrain_rot"] - agg["p1_all6"]) * 100.0
        summary[mname] = agg
        print(
            f"{mname:28s} | {agg['p1_all6']*100:6.1f}% | {agg['p1_B_xmix']*100:6.1f}% | "
            f"{agg['p1_C_load3d']*100:5.1f}% | {agg['p1_E_heavy']*100:4.0f}% | "
            f"{agg['p2a_conj_rot']*100:6.1f}% | {agg['p2a_mean_drift_pp']:5.2f} | "
            f"{agg['p2b_retrain_rot']*100:6.1f}% | {agg['p2b_mean_drift_pp']:5.2f} | "
            f"{agg['p3_oof_all24']*100:5.1f}% | {agg['p3_oof_rot']*100:5.1f}% | {agg['p3_oof_load_comp']*100:5.1f}% | "
            f"{agg['p4_disguise_E_as_D']*100:5.1f}% | {agg['cycle_p95_ms']:6.3f}"
        )

    out_path = pathlib.Path("results/lifelong_plasticity/prototype5_tensor_plasticity_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"seeds": seeds, "summary_mean": summary, "per_seed": per_seed}, f, indent=2)
    print(f"\nSaved to {out_path.resolve()}")


if __name__ == "__main__":
    main()
